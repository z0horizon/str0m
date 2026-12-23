//! Google Congestion Control (GoogCC) Bandwidth Estimation based on TWCC feedback.
//!
//! This implementation is ported from libWebRTC's GoogCC and goes beyond the simplified
//! IETF draft (<https://datatracker.ietf.org/doc/html/draft-ietf-rmcat-gcc-02>) to include
//! WebRTC's production features:
//!
//! - Delay-based control (trendline estimator with AIMD rate control)
//! - Loss-based control (with inherent loss rate estimation)
//! - Probe controller with state machine and multi-stage probing strategy
//! - ALR (Application Limited Region) detection and periodic probing
//! - Link capacity estimation from ALR probes
//!
//! The probe controller in particular closely matches WebRTC's `ProbeController` behavior
//! and default constants, enabling compatible bandwidth discovery with WebRTC endpoints.

use std::cmp::Ordering;
use std::fmt;
use std::time::{Duration, Instant};

use crate::Reason;
use crate::rtp_::{Bitrate, DataSize, TwccClusterId, TwccSendRecord, TwccSeq};
use crate::util::Soonest;

mod alr_detector;
pub(crate) mod api;
mod delay;
mod loss_controller;
mod macros;
mod probe;
mod robust_throughput_estimator;
mod smoother;
mod time;

use alr_detector::AlrDetector;
use delay::DelayController;
use loss_controller::{LossController, LossControllerState};
use macros::log_loss;
use robust_throughput_estimator::RobustThroughputEstimator;
use smoother::EstimateSmoother;

pub(crate) use macros::{log_pacer_media_debt, log_pacer_padding_debt};
#[cfg(test)]
pub(crate) use probe::ProbeKind;
pub(crate) use probe::{BandwidthLimitedCause, ProbeEstimator};
pub(crate) use probe::{ProbeClusterState, ProbeControl};

#[cfg(feature = "_internal_test_exports")]
pub use probe::ProbeClusterConfig;
#[cfg(not(feature = "_internal_test_exports"))]
pub(crate) use probe::ProbeClusterConfig;

const STARTUP_PHASE: Duration = Duration::from_secs(2);
const PROBE_DROP_THROUGHPUT_FRACTION: f64 = 0.85;

/// A probe result below the acked rate is floored slightly under it, so a probe that lost a few
/// packets drains the queue without cutting below what the link just delivered.
/// As libwebrtc's `goog_cc_network_control.cc` (`kProbeDropThroughputFraction`), the floor never
/// lifts the result above the last delay-based estimate.
fn floor_probe(probe: Bitrate, last_estimate: Option<Bitrate>, acked: Option<Bitrate>) -> Bitrate {
    let Some(acked) = acked else {
        return probe;
    };
    let floor = acked * PROBE_DROP_THROUGHPUT_FRACTION;
    probe.max(last_estimate.map_or(floor, |last| last.min(floor)))
}

pub struct Bwe {
    bwe: SendSideBandwidthEstimator,
    desired_bitrate: Bitrate,
    minimum_bitrate: Bitrate,
    smoother: EstimateSmoother,
    /// A probe result that raised the estimate, not yet reported.
    pending_probe_result: Option<Bitrate>,
}

impl Bwe {
    pub fn new(initial: Bitrate) -> Self {
        let send_side_bwe = SendSideBandwidthEstimator::new(initial);
        Bwe {
            bwe: send_side_bwe,
            desired_bitrate: Bitrate::ZERO,
            minimum_bitrate: Bitrate::ZERO,
            smoother: EstimateSmoother::new(),
            pending_probe_result: None,
        }
    }

    pub fn handle_timeout(&mut self, now: Instant, do_probe: bool) -> Option<ProbeClusterConfig> {
        let result = self.bwe.handle_timeout(self.desired_bitrate, do_probe, now);
        if let Some(estimate) = self.bwe.last_estimate() {
            self.smoother.record(now, estimate);
        }
        result
    }

    pub fn start_probe(&mut self, config: ProbeClusterConfig, now: Instant) -> bool {
        self.bwe.start_probe(config, now)
    }

    pub fn end_probe(&mut self, now: Instant, cluster_id: TwccClusterId) {
        self.bwe.end_probe(now, cluster_id);
    }

    pub fn reset(&mut self, init_bitrate: Bitrate) {
        self.bwe.reset(init_bitrate);
        self.smoother = EstimateSmoother::new();
        self.pending_probe_result = None;
    }

    pub fn request_probe(&mut self, target: Bitrate, now: Instant) {
        // The probe control learns the desired bitrate at the next timeout; a request made right
        // after raising it must already be capped by the new value.
        self.bwe.request_probe(target, self.desired_bitrate, now);
    }

    pub fn update<'t>(
        &mut self,
        records: impl Iterator<Item = &'t crate::rtp_::TwccSendRecord>,
        now: Instant,
    ) {
        let before = self.bwe.last_estimate();
        self.bwe.update(records, now);
        let Some(after) = self.bwe.last_estimate() else {
            return;
        };
        if self.bwe.take_probe_applied() && before.is_none_or(|before| after > before) {
            self.pending_probe_result = Some(after);
            self.smoother.reset_to(now, after);
        } else {
            self.smoother.record(now, after);
        }
    }

    /// A probe result that raised the estimate since the last call.
    pub fn poll_probe_result(&mut self) -> Option<Bitrate> {
        self.pending_probe_result.take()
    }

    pub fn poll_estimate(&mut self, smoothing: bool) -> Option<Bitrate> {
        self.smoother.poll(smoothing)
    }

    pub fn poll_timeout(&self) -> (Option<Instant>, Reason) {
        self.bwe.poll_timeout()
    }

    pub fn last_estimate(&self) -> Option<Bitrate> {
        self.bwe.last_estimate()
    }

    pub fn on_media_sent(&mut self, payload_size: DataSize, is_padding: bool, now: Instant) {
        if !is_padding {
            // Update ALR detector with media bytes sent
            self.bwe.on_media_sent(payload_size, now);
        }
    }

    pub fn on_twcc_packet_sent(&mut self, now: Instant) {
        self.bwe.rtt_backoff.on_packet_sent(now);
    }

    pub fn is_overusing(&self) -> bool {
        self.bwe.is_overusing()
    }

    /// The rate to pad up to while the acked rate holds a loss-limited estimate down.
    pub fn loss_padding_rate(&self) -> Option<Bitrate> {
        self.bwe.loss_padding_rate()
    }

    pub fn set_bitrate(&mut self, minimum: Bitrate, desired: Bitrate) {
        self.minimum_bitrate = minimum.min(desired);
        self.desired_bitrate = desired;
    }

    pub fn minimum_bitrate(&self) -> Bitrate {
        self.minimum_bitrate
    }
}

struct SendSideBandwidthEstimator {
    rtt_backoff: RttBasedBackoff,
    delay_controller: DelayController,
    loss_controller: LossController,
    acked_bitrate_estimator: RobustThroughputEstimator,
    probe_control: ProbeControl,
    probe_estimator: ProbeEstimator,
    // First nonempty transport feedback; starts loss estimation and enables ALR probing.
    started_at: Option<Instant>,
    alr_detector: AlrDetector,
    /// The estimate and its cause last handed to the probe control and the ALR detector.
    last_updated_estimate: Option<(Bitrate, BandwidthLimitedCause)>,
    /// A probe result was applied by `update` since `take_probe_applied`.
    probe_applied: bool,
}

#[derive(Default)]
struct RttBasedBackoff {
    // For each acknowledged packet, send time plus time pending at the receiver.
    // The latest such instant gives the minimum propagation RTT in the report.
    propagation_origin: Option<Instant>,
    last_feedback: Option<Instant>,
    last_sent: Option<Instant>,
    last_decrease: Option<Instant>,
    target: Option<Bitrate>,
}

impl RttBasedBackoff {
    fn on_packet_sent(&mut self, now: Instant) {
        self.propagation_origin.get_or_insert(now);
        self.last_sent = Some(now);
    }

    fn on_feedback(&mut self, sorted_packets: &[AckedPacket], now: Instant) {
        let Some(last) = sorted_packets.last() else {
            return;
        };

        self.propagation_origin = sorted_packets
            .iter()
            .map(|packet| {
                let pending = last.remote_recv_time - packet.remote_recv_time;
                packet.local_send_time + pending
            })
            .max();
        self.last_feedback = Some(now);
    }

    fn update(
        &mut self,
        now: Instant,
        current_target: Option<Bitrate>,
        delay_limit: Option<Bitrate>,
    ) {
        // Feedback silence contributes only through the time of the last send.
        let corrected_rtt = self
            .last_feedback
            .max(self.last_sent)
            .zip(self.propagation_origin)
            .map(|(end, origin)| end.saturating_duration_since(origin));
        if corrected_rtt.unwrap_or_default() <= Duration::from_secs(3) {
            self.target = None;
            return;
        }

        let Some(mut target) = current_target else {
            return;
        };
        let floor = Bitrate::kbps(5);
        let interval_elapsed = self
            .last_decrease
            .is_none_or(|last| now - last >= Duration::from_secs(1));
        if target > floor && interval_elapsed {
            target = (target * 0.8).max(floor);
            self.last_decrease = Some(now);
        }
        self.target = Some(
            delay_limit
                .map_or(target, |limit| target.min(limit))
                .max(MIN_BITRATE),
        );
    }
}

const MIN_BITRATE: Bitrate = Bitrate::kbps(40);

impl SendSideBandwidthEstimator {
    pub fn new(initial_bitrate: Bitrate) -> Self {
        let mut alr_detector = AlrDetector::new();
        alr_detector.set_estimated_bitrate(initial_bitrate);

        let mut loss_controller = LossController::new();
        loss_controller.set_bandwidth_estimate(initial_bitrate);

        Self {
            rtt_backoff: RttBasedBackoff::default(),
            delay_controller: DelayController::new(initial_bitrate),
            loss_controller,
            acked_bitrate_estimator: RobustThroughputEstimator::default(),
            probe_control: ProbeControl::new(),
            probe_estimator: ProbeEstimator::new(),
            started_at: None,
            alr_detector,
            last_updated_estimate: None,
            probe_applied: false,
        }
    }

    /// Whether the delay-based detector currently signals overuse.
    ///
    /// This is useful for gating behaviors (like padding/probing) that would otherwise
    /// re-excite the system while we're already congested.
    pub fn is_overusing(&self) -> bool {
        self.delay_controller.is_overusing()
    }

    /// Update ALR detector with actual bytes sent.
    ///
    /// Should be called for media packets (not padding/probes).
    /// This is typically called from the session's packet sending logic.
    pub fn on_media_sent(&mut self, bytes: DataSize, now: Instant) {
        self.alr_detector.on_bytes_sent(bytes, now);
        self.delay_controller
            .set_in_alr(self.alr_detector.alr_start_time().is_some(), now);
    }

    /// Record a packet from a TWCC report.
    pub fn update<'t>(&mut self, records: impl Iterator<Item = &'t TwccSendRecord>, now: Instant) {
        let send_records: Vec<_> = records.collect();
        if send_records.is_empty() {
            return;
        }
        let current_target = self.last_estimate();
        let _ = self.started_at.get_or_insert(now);

        // Feed records to probe estimator for analysis and process any new probe results
        let mut latest_probe_result = None;
        for (_, bitrate) in self.probe_estimator.update(send_records.iter().copied()) {
            latest_probe_result = Some(bitrate);
        }

        let mut acked_packets = vec![];

        let mut count = 0;
        let mut lost = 0;
        for record in send_records.iter() {
            count += 1;
            let Ok(acked_packet) = (*record).try_into() else {
                lost += 1;
                continue;
            };
            acked_packets.push(acked_packet);
        }
        acked_packets.sort_by(AckedPacket::order_by_receive_time);

        self.rtt_backoff.on_feedback(&acked_packets, now);
        self.acked_bitrate_estimator.update(&acked_packets);
        let acked_bitrate = self.acked_bitrate_estimator.current_estimate();

        // Use the latest probe result from this update, if any
        let probe_result = latest_probe_result
            .map(|p| floor_probe(p, self.delay_controller.last_estimate(), acked_bitrate));

        let is_probe_result = probe_result.is_some();

        // Update delay controller with the latest probe result
        let maybe_estimate =
            self.delay_controller
                .update(&acked_packets, acked_bitrate, probe_result, now);
        let probe_applied = is_probe_result && !self.delay_controller.is_overusing();
        if probe_applied {
            self.probe_applied = true;
        }

        let Some(delay_estimate) = maybe_estimate else {
            return;
        };

        // Apply the new delay limit (or probe target) before the RTT decrease.
        let current_target = if probe_applied {
            Some(delay_estimate)
        } else {
            current_target.map(|rate| rate.min(delay_estimate))
        };
        self.rtt_backoff
            .update(now, current_target, Some(delay_estimate));

        let loss = if count == 0 {
            0.0
        } else {
            lost as f64 / count as f64
        };
        log_loss!(loss);

        // During startup with no loss, use delay-based estimate directly
        if in_startup_phase(self.started_at, now) && loss <= 0.001 {
            self.loss_controller.set_bandwidth_estimate(delay_estimate);
            return;
        }

        // When probe succeeds (and was not ignored due to overuse), set bandwidth directly
        if probe_applied {
            self.loss_controller.set_bandwidth_estimate(delay_estimate);
        }

        if let Some(acked_bitrate) = acked_bitrate {
            self.loss_controller.set_acknowledged_bitrate(acked_bitrate);
        }

        // This corresponds to UpdateLossBasedEstimator + UpdateEstimate
        self.loss_controller
            .update_bandwidth_estimate(&send_records, delay_estimate);

        // Feed the (possibly combined) estimate into subcomponents wanting it.
        self.propagate_estimate();
    }

    pub fn poll_timeout(&self) -> (Option<Instant>, Reason) {
        let delay_timeout = Some(self.delay_controller.poll_timeout());
        let probe_timeout = Some(self.probe_control.poll_timeout());
        let probe_estimator_timeout = Some(self.probe_estimator.poll_timeout());
        (delay_timeout, Reason::BweDelayControl)
            .soonest((probe_timeout, Reason::BweProbeControl))
            .soonest((probe_estimator_timeout, Reason::BweProbeEstimator))
    }

    /// Handle periodic timeout for BWE components.
    pub fn handle_timeout(
        &mut self,
        desired_bitrate: Bitrate,
        do_probe: bool,
        now: Instant,
    ) -> Option<ProbeClusterConfig> {
        let current_target = self.last_estimate();
        self.delay_controller
            .handle_timeout(self.acked_bitrate_estimator.current_estimate(), now);

        self.rtt_backoff
            .update(now, current_target, self.delay_controller.last_estimate());

        // Update probe control with desired bitrate.
        self.probe_control.set_desired_bitrate(desired_bitrate);

        // Empty media queues are application-limited too. Advance the budget
        // without charging probe/padding bytes, including before the first media.
        if do_probe {
            self.alr_detector.handle_timeout(now);
        }

        // Get ALR state and forward to delay, probe, and loss controllers
        let alr_start_time = self.alr_detector.alr_start_time();
        self.delay_controller
            .set_in_alr(alr_start_time.is_some(), now);
        // ALR probing requires feedback for at least one sent packet.
        if let Some(t) = alr_start_time.filter(|_| self.started_at.is_some()) {
            self.probe_control.set_alr_start_time(t);
        } else {
            self.probe_control.set_alr_stop_time(now);
        }

        self.loss_controller.set_alr_start_time(alr_start_time);

        // Clean up expired probe cluster state
        self.probe_estimator.handle_timeout(now);

        // Feed the current estimate into subcontrollers, if it changed.
        self.propagate_estimate();

        // If we can't probe, clear any pending/active probes
        if !do_probe {
            self.probe_estimator.clear_probes();
        }

        self.probe_control.enable(do_probe);

        // Timeout-driven probe logic (WebRTC `Process()` equivalent).
        self.probe_control.handle_timeout(now)
    }

    fn propagate_estimate(&mut self) {
        // Do we have a value?
        let Some(estimate) = self.last_estimate() else {
            return;
        };
        let cause = self.bandwidth_limited_cause();
        self.propagate(estimate, cause);
    }

    fn propagate(&mut self, estimate: Bitrate, cause: BandwidthLimitedCause) {
        // The cause alone can change while the estimate holds: a stale overuse cause would keep
        // blocking every probe until the estimate moves again.
        if self.last_updated_estimate == Some((estimate, cause)) {
            return;
        }

        self.probe_control.set_estimated_bitrate(estimate, cause);
        self.alr_detector.set_estimated_bitrate(estimate);

        self.last_updated_estimate = Some((estimate, cause));
    }

    fn bandwidth_limited_cause(&self) -> BandwidthLimitedCause {
        if self.delay_controller.is_overusing() {
            return BandwidthLimitedCause::DelayBasedLimitedDelayIncreased;
        }

        match self.loss_controller.loss_based_result().state {
            LossControllerState::DelayBased => BandwidthLimitedCause::DelayBasedLimited,
            LossControllerState::Increasing => BandwidthLimitedCause::LossLimitedBweIncreasing,
            LossControllerState::Decreasing => BandwidthLimitedCause::LossLimitedBwe,
        }
    }

    pub fn loss_padding_rate(&self) -> Option<Bitrate> {
        if self.rtt_backoff.target.is_some() {
            return None;
        }
        self.loss_controller.padding_rate()
    }

    /// Get the latest estimate.
    pub fn last_estimate(&self) -> Option<Bitrate> {
        if let Some(target) = self.rtt_backoff.target {
            return Some(target);
        }

        let delay_estimate = self.delay_controller.last_estimate();

        let loss_result = self.loss_controller.loss_based_result();

        // Only apply loss-based limiting when actively in a loss-limiting state
        match loss_result.state {
            LossControllerState::DelayBased => {
                // Loss controller defers to delay-based estimate
                delay_estimate
            }
            LossControllerState::Decreasing | LossControllerState::Increasing => {
                // Loss controller is actively limiting or recovering
                match (delay_estimate, loss_result.bandwidth_estimate) {
                    (Some(de), Some(le)) => Some(de.min(le)),
                    (None, le @ Some(_)) => le,
                    (de @ Some(_), None) => de,
                    (None, None) => None,
                }
            }
        }
    }

    /// Start analyzing a probe cluster.
    ///
    /// This should be called when the pacer starts sending a probe cluster,
    /// to tell the estimator which cluster to watch for in TWCC feedback.
    /// Returns `true` if the probe was started, `false` if rejected.
    pub fn start_probe(&mut self, config: ProbeClusterConfig, now: Instant) -> bool {
        self.probe_estimator.probe_start(config, now)
    }

    /// End a probe cluster and mark it for cleanup.
    ///
    /// This should be called when the pacer finishes sending a probe cluster.
    /// The estimator will continue collecting feedback for a cluster history period
    /// to allow late-arriving TWCC reports to refine the estimate.
    pub fn end_probe(&mut self, now: Instant, cluster_id: TwccClusterId) {
        self.probe_estimator.end_probe(now, cluster_id);
    }

    pub fn reset(&mut self, init_bitrate: Bitrate) {
        *self = Self::new(init_bitrate);
    }

    /// Whether `update` applied a probe result since the last call.
    pub fn take_probe_applied(&mut self) -> bool {
        std::mem::take(&mut self.probe_applied)
    }

    pub fn request_probe(&mut self, target: Bitrate, desired: Bitrate, now: Instant) {
        self.propagate_estimate();
        self.probe_control.set_desired_bitrate(desired);
        self.probe_control.request_probe(target, now);
    }
}

/// A RTP packet that has been sent and acknowledged by the receiver in a TWCC report.
#[derive(Debug, Copy, Clone)]
pub struct AckedPacket {
    /// The TWCC sequence number
    seq_no: TwccSeq,
    /// The size of the packets in bytes.
    size: DataSize,
    /// When we sent the packet
    local_send_time: Instant,
    /// When the packet was received at the remote, note this Instant is only usable with other
    /// instants of the same type i.e. those that represent a TWCC reported receive time for this
    /// session.
    remote_recv_time: Instant,
    /// The local time when received confirmation that the other side received the seq i.e. when we
    /// received the TWCC report for this packet.
    local_recv_time: Instant,
}

impl AckedPacket {
    fn rtt(&self) -> Duration {
        self.local_recv_time - self.local_send_time
    }

    fn order_by_receive_time(lhs: &Self, rhs: &Self) -> Ordering {
        if lhs.remote_recv_time != rhs.remote_recv_time {
            lhs.remote_recv_time.cmp(&rhs.remote_recv_time)
        } else if lhs.local_send_time != rhs.local_send_time {
            lhs.local_send_time.cmp(&rhs.local_send_time)
        } else {
            lhs.seq_no.cmp(&rhs.seq_no)
        }
    }
}

// NB: Extracted for lifetime reasons
fn in_startup_phase(started_at: Option<Instant>, now: Instant) -> bool {
    started_at
        .map(|s| now.duration_since(s) <= STARTUP_PHASE)
        .unwrap_or(false)
}

impl TryFrom<&TwccSendRecord> for AckedPacket {
    type Error = ();

    fn try_from(value: &TwccSendRecord) -> Result<Self, Self::Error> {
        let Some(remote_recv_time) = value.remote_recv_time() else {
            return Err(());
        };
        let Some(local_recv_time) = value.local_recv_time() else {
            return Err(());
        };

        Ok(Self {
            seq_no: value.seq(),
            size: value.size().into(),
            local_send_time: value.local_send_time(),
            remote_recv_time,
            local_recv_time,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BandwidthUsage {
    Overuse,
    Normal,
    Underuse,
}

impl fmt::Display for BandwidthUsage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BandwidthUsage::Overuse => write!(f, "overuse"),
            BandwidthUsage::Normal => write!(f, "normal"),
            BandwidthUsage::Underuse => write!(f, "underuse"),
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::rtp_::TwccPacketId;

    #[test]
    fn rtt_backoff_tracks_sends_during_feedback_silence_and_recovers() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut bwe = Bwe::new(Bitrate::kbps(100));
        bwe.on_twcc_packet_sent(start);
        bwe.on_twcc_packet_sent(at(3000));
        bwe.handle_timeout(at(3500), false);
        assert_eq!(bwe.last_estimate(), Some(Bitrate::kbps(100)));

        bwe.on_twcc_packet_sent(at(3501));
        bwe.handle_timeout(at(3501), false);
        assert_eq!(bwe.last_estimate(), Some(Bitrate::kbps(80)));
        let lost = TwccSendRecord::test_new(TwccPacketId::new(1u64), start, 240, at(4500), None);
        bwe.update([&lost].into_iter(), at(4500));
        bwe.handle_timeout(at(4500), false);
        assert_eq!(bwe.last_estimate(), Some(Bitrate::kbps(80)));
        bwe.handle_timeout(at(4501), false);
        assert_eq!(bwe.last_estimate(), Some(Bitrate::kbps(64)));

        bwe.on_twcc_packet_sent(at(4502));
        let ack = TwccSendRecord::test_new(
            TwccPacketId::new(2u64),
            at(4502),
            240,
            at(4550),
            Some(at(4510)),
        );
        bwe.update([&ack].into_iter(), at(4550));
        assert!(bwe.last_estimate().unwrap() > Bitrate::kbps(64));
    }

    #[test]
    fn rtt_backoff_subtracts_receiver_wait_and_applies_target_limits() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut bwe = Bwe::new(Bitrate::kbps(100));
        let ack = |id, sent, received| {
            TwccSendRecord::test_new(
                TwccPacketId::new(id),
                at(sent),
                240,
                at(5000),
                Some(at(received)),
            )
        };
        // The reordered packet waits 2 s at the receiver. Its corrected RTT is 2.9 s.
        let early = ack(2u64, 100, 1000);
        let late = ack(1u64, 0, 3000);
        bwe.update([&late, &early].into_iter(), at(5000));
        assert!(bwe.bwe.rtt_backoff.target.is_none());

        let backoff = &mut bwe.bwe.rtt_backoff;
        backoff.on_packet_sent(at(5101));
        backoff.update(at(5101), Some(Bitrate::kbps(100)), Some(Bitrate::kbps(70)));
        assert_eq!(backoff.target, Some(Bitrate::kbps(70)));
        backoff.update(at(5102), backoff.target, Some(Bitrate::kbps(6)));
        assert_eq!(backoff.target, Some(MIN_BITRATE));
        backoff.update(at(6101), backoff.target, None);
        assert_eq!(backoff.target, Some(MIN_BITRATE));
    }

    #[test]
    fn alr_probing_waits_for_nonempty_transport_feedback() {
        let start = Instant::now();
        let desired = Bitrate::mbps(3);
        let mut bwe = SendSideBandwidthEstimator::new(Bitrate::kbps(300));

        // Initial discovery must work before feedback or media exists.
        assert!(bwe.handle_timeout(desired, true, start).is_some());
        assert!(bwe.handle_timeout(desired, true, start).is_some());
        for second in 1..=7 {
            let now = start + Duration::from_secs(second);
            bwe.update(std::iter::empty(), now);
            assert!(
                bwe.handle_timeout(desired, true, now).is_none(),
                "empty feedback must not authorize periodic ALR probes"
            );
        }
        assert!(bwe.alr_detector.alr_start_time().is_some());
        assert!(bwe.started_at.is_none());

        // Feedback for an actual sent packet authorizes ALR discovery.
        let now = start + Duration::from_secs(8);
        let record = TwccSendRecord::test_new(
            TwccPacketId::new(1u64),
            now - Duration::from_millis(20),
            240,
            now,
            Some(now - Duration::from_millis(10)),
        );
        bwe.update(std::iter::once(&record), now);
        let probe = bwe.handle_timeout(desired, true, now).unwrap();
        assert!(probe.is_alr_probe());

        // A reset starts discovery afresh, including the feedback requirement.
        bwe.reset(Bitrate::kbps(300));
        assert!(bwe.handle_timeout(desired, true, now).is_some());
        assert!(bwe.handle_timeout(desired, true, now).is_some());
        for second in 1..=7 {
            assert!(
                bwe.handle_timeout(desired, true, now + Duration::from_secs(second))
                    .is_none()
            );
        }
    }

    #[test]
    fn bitrate_targets_survive_estimator_reset() {
        let mut bwe = Bwe::new(Bitrate::kbps(300));
        bwe.set_bitrate(Bitrate::kbps(800), Bitrate::mbps(3));
        bwe.reset(Bitrate::kbps(200));
        assert_eq!(bwe.minimum_bitrate(), Bitrate::kbps(800));
        assert_eq!(bwe.desired_bitrate, Bitrate::mbps(3));
        assert_eq!(bwe.last_estimate(), Some(Bitrate::kbps(200)));
    }

    #[test]
    fn minimum_is_clamped_to_desired_and_can_be_cleared() {
        let mut bwe = Bwe::new(Bitrate::kbps(300));
        bwe.set_bitrate(Bitrate::mbps(2), Bitrate::mbps(1));
        assert_eq!(bwe.minimum_bitrate(), Bitrate::mbps(1));
        assert_eq!(bwe.desired_bitrate, Bitrate::mbps(1));
        bwe.set_bitrate(Bitrate::ZERO, Bitrate::mbps(1));
        assert_eq!(bwe.minimum_bitrate(), Bitrate::ZERO);
        assert_eq!(bwe.desired_bitrate, Bitrate::mbps(1));
    }

    #[test]
    fn a_cause_change_alone_reaches_the_probe_control() {
        let now = Instant::now();
        let mut bwe = SendSideBandwidthEstimator::new(Bitrate::kbps(500));
        bwe.probe_control.enable(true);
        bwe.probe_control.set_desired_bitrate(Bitrate::mbps(3));

        bwe.propagate(
            Bitrate::kbps(500),
            BandwidthLimitedCause::DelayBasedLimitedDelayIncreased,
        );
        bwe.propagate(Bitrate::kbps(500), BandwidthLimitedCause::DelayBasedLimited);

        bwe.request_probe(Bitrate::mbps(1), Bitrate::mbps(3), now);
        let probe = bwe
            .probe_control
            .handle_timeout(now)
            .expect("the requested probe");
        assert_eq!(probe.target_bitrate(), Bitrate::mbps(1));
    }

    #[test]
    fn low_probe_result_is_floored_at_acked_rate_without_exceeding_last_estimate() {
        assert_eq!(
            floor_probe(
                Bitrate::kbps(1_000),
                Some(Bitrate::kbps(3_000)),
                Some(Bitrate::kbps(2_000)),
            ),
            Bitrate::kbps(1_700)
        );
        assert_eq!(
            floor_probe(
                Bitrate::kbps(1_000),
                Some(Bitrate::kbps(1_200)),
                Some(Bitrate::kbps(2_000)),
            ),
            Bitrate::kbps(1_200)
        );
    }

    #[test]
    fn request_probe_uses_updated_desired_bitrate_immediately() {
        let now = Instant::now();
        let mut bwe = SendSideBandwidthEstimator::new(Bitrate::kbps(700));
        bwe.probe_control.enable(true);
        bwe.probe_control.set_desired_bitrate(Bitrate::mbps(1));
        bwe.probe_control
            .set_estimated_bitrate(Bitrate::kbps(700), BandwidthLimitedCause::DelayBasedLimited);
        while bwe.probe_control.handle_timeout(now).is_some() {}

        let later = now + Duration::from_secs(2);
        bwe.request_probe(Bitrate::kbps(2_500), Bitrate::mbps(3), later);
        let probe = bwe
            .probe_control
            .handle_timeout(later)
            .expect("the requested probe");
        assert_eq!(probe.target_bitrate(), Bitrate::kbps(2_500));
    }

    #[test]
    fn reset_clears_smoother_and_unsmoothed_reports_without_waiting_for_timeout() {
        let now = Instant::now();
        let mut bwe = Bwe::new(Bitrate::kbps(500));
        bwe.handle_timeout(now, false);
        assert_eq!(bwe.poll_estimate(false), Some(Bitrate::kbps(500)));

        // Reset must clear smoother state so the new initial estimate is emitted after reset.
        bwe.reset(Bitrate::kbps(500));
        bwe.handle_timeout(now + Duration::from_millis(50), false);
        assert_eq!(bwe.poll_estimate(false), Some(Bitrate::kbps(500)));

        // Feed real TWCC updates with growing queuing delay so DelayController detects overuse
        // and cuts the estimate during `Bwe::update`; unsmoothed polling must emit it immediately
        // without waiting for `handle_timeout`.
        let mut seq = 1u64;
        for batch in 0..4u64 {
            let base = now + Duration::from_millis(60 + batch * 150);
            let mut records = Vec::new();
            for i in 0..10u64 {
                let idx = batch * 10 + i;
                let send_t = base + Duration::from_millis(i * 15);
                let recv_t = send_t + Duration::from_millis(20 + idx * 10);
                records.push(TwccSendRecord::test_new(
                    TwccPacketId::new(seq),
                    send_t,
                    1200,
                    recv_t,
                    Some(recv_t),
                ));
                seq += 1;
            }
            bwe.update(records.iter(), base + Duration::from_millis(200));
        }
        let updated = bwe
            .poll_estimate(false)
            .expect("Bwe::update must record changed estimate immediately for unsmoothed polling");
        assert!(updated < Bitrate::kbps(500), "got {updated}");
    }

    #[test]
    fn loss_padding_rate_is_suppressed_during_rtt_backoff() {
        let now = Instant::now();
        let mut bwe = Bwe::new(Bitrate::kbps(2_000));
        bwe.handle_timeout(now, false);

        // First establish a healthy acked bitrate and push LossController into a loss-limited
        // state (~25% loss at ~800 kbps), then drop acked throughput below `estimate / 1.5` so
        // `loss_padding_rate()` is genuinely active before RTT backoff engages.
        let mut seq = 1u64;
        for batch in 0..6u64 {
            let base = now + Duration::from_millis(batch * 300);
            let mut records = Vec::new();
            for i in 0..20u64 {
                let send_t = base + Duration::from_millis(i * 10);
                let recv_t = send_t + Duration::from_millis(20);
                let remote = (i % 4 != 0).then_some(recv_t);
                records.push(TwccSendRecord::test_new(
                    TwccPacketId::new(seq),
                    send_t,
                    1_200,
                    recv_t,
                    remote,
                ));
                seq += 1;
            }
            bwe.update(records.iter(), base + Duration::from_millis(220));
        }
        // Clear loss at moderate throughput (~720 kbps) so LossController exits HOLD and
        // transitions `Decreasing -> Increasing` while staying below the 2 Mbps delay estimate.
        for batch in 0..8u64 {
            let base = now + Duration::from_millis(2_000 + batch * 300);
            let mut records = Vec::new();
            for i in 0..20u64 {
                let send_t = base + Duration::from_millis(i * 10);
                let recv_t = send_t + Duration::from_millis(20);
                records.push(TwccSendRecord::test_new(
                    TwccPacketId::new(seq),
                    send_t,
                    900,
                    recv_t,
                    Some(recv_t),
                ));
                seq += 1;
            }
            bwe.update(records.iter(), base + Duration::from_millis(220));
        }
        // Now drop acked throughput below `estimate / rampup_factor` while staying in
        // `Increasing` (within one observation window) so `loss_padding_rate()` activates.
        let mut quiet = Vec::new();
        for i in 0..10u64 {
            let send_t = now + Duration::from_millis(4_500 + i * 20);
            let recv_t = send_t + Duration::from_millis(20);
            quiet.push(TwccSendRecord::test_new(
                TwccPacketId::new(seq),
                send_t,
                100,
                recv_t,
                Some(recv_t),
            ));
            seq += 1;
        }
        bwe.update(quiet.iter(), now + Duration::from_millis(4_720));
        assert!(
            bwe.loss_padding_rate().is_some(),
            "precondition: loss padding must be active in Increasing state before RTT backoff"
        );

        let silent_start = now + Duration::from_secs(5);
        bwe.on_twcc_packet_sent(silent_start);
        bwe.on_twcc_packet_sent(silent_start + Duration::from_secs(4));
        bwe.handle_timeout(silent_start + Duration::from_secs(4), false);
        assert!(bwe.bwe.rtt_backoff.target.is_some());
        assert_eq!(bwe.loss_padding_rate(), None);
    }

    #[test]
    fn probe_result_emits_only_when_probe_raises_estimate() {
        let now = Instant::now();
        let mut bwe = Bwe::new(Bitrate::kbps(500));
        bwe.handle_timeout(now, false);
        assert_eq!(bwe.poll_estimate(true), Some(Bitrate::kbps(500)));

        // Raising probe (~1.6 Mbps): must emit `poll_probe_result()` and reset the smoother so
        // smoothed polling sees the jump immediately rather than averaging with 500 kbps.
        let c1 = TwccClusterId::from(1u64);
        bwe.start_probe(
            ProbeClusterConfig::new(c1, Bitrate::mbps(2), super::probe::ProbeKind::Initial),
            now + Duration::from_millis(100),
        );
        let mut raise_records = Vec::new();
        for i in 0..8u64 {
            let send_t = now + Duration::from_millis(100 + i * 6);
            let recv_t = send_t + Duration::from_millis(10);
            raise_records.push(TwccSendRecord::test_new(
                TwccPacketId::with_cluster(i + 1, c1),
                send_t,
                1_200,
                recv_t,
                Some(recv_t),
            ));
        }
        bwe.update(raise_records.iter(), now + Duration::from_millis(160));
        let raised = bwe
            .poll_probe_result()
            .expect("raising probe must emit ProbeResult");
        assert!(raised > Bitrate::kbps(1_000), "got {raised}");
        assert_eq!(bwe.poll_estimate(true), Some(raised));
        assert_eq!(bwe.poll_probe_result(), None);

        // Lowering probe (~320 kbps < raised): must NOT emit `ProbeResult`.
        let c2 = TwccClusterId::from(2u64);
        bwe.start_probe(
            ProbeClusterConfig::new(c2, Bitrate::kbps(400), super::probe::ProbeKind::PeriodicAlr),
            now + Duration::from_millis(500),
        );
        let mut lower_records = Vec::new();
        for i in 0..8u64 {
            let send_t = now + Duration::from_millis(500 + i * 30);
            let recv_t = send_t + Duration::from_millis(10);
            lower_records.push(TwccSendRecord::test_new(
                TwccPacketId::with_cluster(100 + i, c2),
                send_t,
                1_200,
                recv_t,
                Some(recv_t),
            ));
        }
        bwe.update(lower_records.iter(), now + Duration::from_millis(800));
        assert_eq!(
            bwe.poll_probe_result(),
            None,
            "lowering probe must not emit ProbeResult"
        );
    }

    #[test]
    fn request_probe_blocked_by_fresh_overuse_during_startup_phase() {
        let now = Instant::now();
        let mut bwe = SendSideBandwidthEstimator::new(Bitrate::kbps(500));
        bwe.probe_control.enable(true);
        bwe.probe_control.set_desired_bitrate(Bitrate::mbps(3));
        while bwe.probe_control.handle_timeout(now).is_some() {}

        // Within the 2 s STARTUP_PHASE (0% loss), drive DelayController into overuse via
        // `update()` (which returns early before loss control). `request_probe()` must still
        // propagate the fresh overuse cause and refuse to queue a probe into congestion.
        let mut seq = 1u64;
        for batch in 0..4u64 {
            let base = now + Duration::from_millis(100 + batch * 150);
            let mut records = Vec::new();
            for i in 0..10u64 {
                let idx = batch * 10 + i;
                let send_t = base + Duration::from_millis(i * 15);
                let recv_t = send_t + Duration::from_millis(20 + idx * 10);
                records.push(TwccSendRecord::test_new(
                    TwccPacketId::new(seq),
                    send_t,
                    1_200,
                    recv_t,
                    Some(recv_t),
                ));
                seq += 1;
            }
            bwe.update(records.iter(), base + Duration::from_millis(200));
        }
        assert!(bwe.is_overusing(), "precondition: must be overusing");

        let at = now + Duration::from_millis(900);
        bwe.request_probe(Bitrate::mbps(2), Bitrate::mbps(3), at);
        assert!(
            bwe.probe_control.handle_timeout(at).is_none(),
            "request_probe during startup overuse must not queue a probe"
        );
    }
}
