use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::super::macros::{log_bitrate_estimate, log_delay_variation};
use super::super::{AckedPacket, BandwidthUsage, MIN_BITRATE};
use super::arrival_group::ArrivalGroupAccumulator;
use super::rate_control::RateControl;
use super::trendline::TrendlineEstimator;
use crate::rtp_::Bitrate;
use crate::util::{MovingAverage, already_happened};

const MAX_RTT_HISTORY_WINDOW: usize = 32;
const UPDATE_INTERVAL: Duration = Duration::from_millis(25);
/// The maximum time we keep updating our estimate without receiving a TWCC report.
const MAX_TWCC_GAP: Duration = Duration::from_millis(500);
/// Matches libwebrtc `kStreamTimeOut`: silence past this resets the arrival-group and trendline
/// detectors so stale pre-silence delay history cannot trigger overuse when traffic resumes.
const STREAM_TIMEOUT: Duration = Duration::from_secs(2);
/// RFC 6298: Exponentially Weighted Moving Average smoothing factor for RTT (alpha = 1/8)
const RTT_SMOOTHING_FACTOR: f64 = 0.125;

/// Delay controller for googcc inspired BWE.
///
/// This controller attempts to estimate the available send bandwidth by looking at the variations
/// in packet arrival times for groups of packets sent together. Broadly, if the delay variation is
/// increasing this indicates overuse.
pub struct DelayController {
    arrival_group_accumulator: ArrivalGroupAccumulator,
    trendline_estimator: TrendlineEstimator,
    rate_control: RateControl,
    /// Last estimate produced, unlike [`next_estimate`] this will always have a value after the
    /// first estimate.
    last_estimate: Option<Bitrate>,
    /// Smoothed RTT using EWMA (RFC 6298, alpha = 1/8).
    smoothed_rtt: MovingAverage,
    /// History of the max RTT derived for each TWCC report (kept for fallback).
    max_rtt_history: VecDeque<Duration>,

    /// The next time we should poll.
    next_timeout: Instant,
    /// The last time we ingested a non-empty TWCC report.
    last_twcc_report: Option<Instant>,
}

impl DelayController {
    pub fn new(initial_bitrate: Bitrate) -> Self {
        Self {
            arrival_group_accumulator: ArrivalGroupAccumulator::default(),
            trendline_estimator: TrendlineEstimator::new(20),
            rate_control: RateControl::new(initial_bitrate, MIN_BITRATE, Bitrate::gbps(10)),
            last_estimate: Some(initial_bitrate),
            smoothed_rtt: MovingAverage::new(RTT_SMOOTHING_FACTOR),
            max_rtt_history: VecDeque::default(),
            next_timeout: already_happened(),
            last_twcc_report: None,
        }
    }

    /// Record a packet from a TWCC report.
    pub fn update(
        &mut self,
        acked: &[AckedPacket],
        acked_bitrate: Option<Bitrate>,
        probe_bitrate: Option<Bitrate>,
        now: Instant,
    ) -> Option<Bitrate> {
        if self.stream_timed_out(now) {
            self.reset_delay_detector();
        }

        let mut max_rtt = None;

        for acked_packet in acked {
            max_rtt = max_rtt.max(Some(acked_packet.rtt()));
            if let Some(delay_variation) = self
                .arrival_group_accumulator
                .accumulate_packet(acked_packet)
            {
                log_delay_variation!(delay_variation.arrival_delta);

                // Got a new delay variation, add it to the trendline.
                //
                // IMPORTANT: Match WebRTC's TrendlineEstimator time base.
                // WebRTC calls Detect/UpdateThreshold with `arrival_time_ms` (remote receive time),
                // not the local "time we processed this feedback". Using the remote receive time
                // avoids threshold adaptation artifacts when many deltas are processed in one
                // feedback batch (e.g. TWCC reports).
                //
                // Note: We use remote timestamps for relative timing only (computing time deltas
                // between packets). Clock skew doesn't matter since we're measuring trends in
                // delay variations, not absolute times.
                self.trendline_estimator
                    .add_delay_observation(delay_variation, delay_variation.last_remote_recv_time);
            }
        }

        if let Some(rtt) = max_rtt {
            self.update_rtt(rtt);
        }

        let new_hypothesis = self.trendline_estimator.hypothesis();

        self.update_estimate(
            new_hypothesis,
            acked_bitrate,
            probe_bitrate,
            self.get_smoothed_rtt(),
            now,
        );
        if !acked.is_empty() || probe_bitrate.is_some() {
            self.last_twcc_report = Some(now);
        }

        self.last_estimate
    }

    pub fn poll_timeout(&self) -> Instant {
        self.next_timeout
    }

    pub fn handle_timeout(&mut self, acked_bitrate: Option<Bitrate>, now: Instant) {
        if now < self.next_timeout {
            return;
        }

        if self.stream_timed_out(now) {
            self.reset_delay_detector();
        }

        if !self.trendline_hypothesis_valid(now) {
            // We haven't received a TWCC report in a while. The trendline hypothesis can
            // no longer be considered valid. We need another TWCC report before we can update
            // estimates.
            //
            // Set this even if we didn't update, otherwise we get stuck in a poll -> handle loop
            // that starves the run loop. Matches `update_estimate` cadence (`UPDATE_INTERVAL`)
            // so 0 ms loopback RTTs cannot spin `poll_timeout`.
            self.next_timeout = now + UPDATE_INTERVAL;
            return;
        }

        self.update_estimate(
            self.trendline_estimator.hypothesis(),
            acked_bitrate,
            None,
            self.get_smoothed_rtt(),
            now,
        );
    }

    /// Get the latest estimate.
    pub fn last_estimate(&self) -> Option<Bitrate> {
        self.last_estimate
    }

    /// Whether the delay-based detector currently signals overuse.
    ///
    /// This is useful for gating behaviors (like probing) that would otherwise
    /// re-excite the system while we're already congested.
    pub fn is_overusing(&self) -> bool {
        self.trendline_estimator.hypothesis() == BandwidthUsage::Overuse
    }

    /// Forwards current ALR state to the underlying rate controller.
    pub fn set_in_alr(&mut self, in_alr: bool, now: Instant) {
        self.rate_control.set_in_alr(in_alr, now);
    }

    /// Update smoothed RTT using EWMA (RFC 6298, alpha = 1/8).
    fn update_rtt(&mut self, rtt: Duration) {
        // Keep history as fallback in case smoothed RTT is not yet available
        while self.max_rtt_history.len() >= MAX_RTT_HISTORY_WINDOW {
            self.max_rtt_history.pop_front();
        }
        self.max_rtt_history.push_back(rtt);

        // Update smoothed RTT using EWMA: smoothed = (7/8) * smoothed + (1/8) * sample
        self.smoothed_rtt.update(rtt.as_secs_f64());
    }

    /// Get the current smoothed RTT, with fallback to mean of history if not yet available.
    fn get_smoothed_rtt(&self) -> Option<Duration> {
        // Try smoothed RTT first (EWMA)
        if let Some(avg_secs) = self.smoothed_rtt.get() {
            return Some(Duration::from_secs_f64(avg_secs));
        }

        // Fallback to mean of history during initialization
        if self.max_rtt_history.is_empty() {
            return None;
        }

        let sum = self
            .max_rtt_history
            .iter()
            .fold(Duration::ZERO, |acc, rtt| acc + *rtt);
        Some(sum / self.max_rtt_history.len() as u32)
    }

    fn update_estimate(
        &mut self,
        hypothesis: BandwidthUsage,
        observed_bitrate: Option<Bitrate>,
        probe_bitrate: Option<Bitrate>,
        mean_max_rtt: Option<Duration>,
        now: Instant,
    ) {
        // WebRTC's logic from delay_based_bwe.cc MaybeUpdateEstimate():
        // - While overusing, ignore any probe result and apply delay-based rate control
        // - Otherwise, apply a probe result directly and skip delay-based updates
        // - Otherwise, apply normal delay-based rate control
        //
        // Skipping the delay-based update keeps a probe result from being overridden at once by
        // the queuing delay the probe itself caused. A probe that ends in overuse measured a
        // queue, not capacity.
        let probe_bitrate = probe_bitrate.filter(|_| hypothesis != BandwidthUsage::Overuse);
        if let Some(probe_rate) = probe_bitrate {
            // Apply probe result directly, bypassing delay-based updates
            self.rate_control.set_probe_result(probe_rate, now);
            let estimated_rate = self.rate_control.estimated_bitrate();
            log_bitrate_estimate!(estimated_rate.as_f64());
            self.last_estimate = Some(estimated_rate);
        } else if let Some(observed_bitrate) = observed_bitrate {
            // No probe result, apply normal delay-based rate control
            self.rate_control
                .update(hypothesis.into(), observed_bitrate, mean_max_rtt, now);
            let estimated_rate = self.rate_control.estimated_bitrate();

            log_bitrate_estimate!(estimated_rate.as_f64());
            self.last_estimate = Some(estimated_rate);
        }

        // Set this even if we didn't update, otherwise we get stuck in a poll -> handle loop
        // that starves the run loop.
        self.next_timeout = now + UPDATE_INTERVAL;
    }

    fn stream_timed_out(&self, now: Instant) -> bool {
        self.last_twcc_report
            .is_some_and(|last| now.saturating_duration_since(last) > STREAM_TIMEOUT)
    }

    fn reset_delay_detector(&mut self) {
        self.arrival_group_accumulator = ArrivalGroupAccumulator::default();
        self.trendline_estimator = TrendlineEstimator::new(20);
        self.last_twcc_report = None;
    }

    /// Whether the current trendline hypothesis is valid i.e. not too old.
    fn trendline_hypothesis_valid(&self, now: Instant) -> bool {
        self.last_twcc_report.is_some_and(|last| {
            now.saturating_duration_since(last)
                <= self
                    .get_smoothed_rtt()
                    .map(|rtt| (rtt * 2).max(UPDATE_INTERVAL))
                    .unwrap_or(MAX_TWCC_GAP)
                    .min(UPDATE_INTERVAL * 2)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periodic_updates_respect_their_deadline() {
        let start = Instant::now();
        let mut controller = DelayController::new(Bitrate::kbps(300));
        let throughput = Some(Bitrate::mbps(1));
        let estimate = controller.update(&[], throughput, None, start);
        let deadline = controller.poll_timeout();
        let early = start + Duration::from_millis(1);

        controller.handle_timeout(throughput, early);
        assert_eq!(controller.poll_timeout(), deadline);
        assert_eq!(controller.last_estimate(), estimate);

        let probe = Some(Bitrate::kbps(600));
        assert_eq!(controller.update(&[], throughput, probe, early), probe);
        let deadline = early + UPDATE_INTERVAL;
        assert_eq!(controller.poll_timeout(), deadline);

        controller.handle_timeout(throughput, deadline);
        assert!(controller.last_estimate().unwrap() > probe.unwrap());
        assert_eq!(controller.poll_timeout(), deadline + UPDATE_INTERVAL);
    }

    #[test]
    fn probe_result_is_ignored_while_overusing() {
        let now = Instant::now();
        let mut c = DelayController::new(Bitrate::kbps(1000));
        let observed = Some(Bitrate::kbps(1000));

        c.update_estimate(BandwidthUsage::Normal, observed, None, None, now);
        let before = c.last_estimate().unwrap();
        let later = now + Duration::from_millis(300);
        c.update_estimate(
            BandwidthUsage::Overuse,
            observed,
            Some(Bitrate::kbps(2000)),
            None,
            later,
        );

        assert!(c.last_estimate().unwrap() <= before);
    }

    #[test]
    fn probe_result_after_overuse_ends_is_applied() {
        let now = Instant::now();
        let mut c = DelayController::new(Bitrate::kbps(1000));
        let observed = Some(Bitrate::kbps(1000));
        let probe = Some(Bitrate::kbps(2000));

        c.update_estimate(BandwidthUsage::Overuse, observed, probe, None, now);
        let later = now + Duration::from_millis(300);
        c.update_estimate(BandwidthUsage::Normal, observed, probe, None, later);

        assert_eq!(c.last_estimate(), Some(Bitrate::kbps(2000)));
    }

    #[test]
    fn expired_hypothesis_advances_timeout_by_update_interval_even_with_zero_rtt() {
        use crate::rtp_::DataSize;

        let now = Instant::now();
        let mut c = DelayController::new(Bitrate::kbps(500));

        c.handle_timeout(None, now);
        assert_eq!(c.poll_timeout(), now + UPDATE_INTERVAL);

        let zero_rtt_pkt = AckedPacket {
            seq_no: 1u64.into(),
            size: DataSize::bytes(1200),
            local_send_time: now,
            remote_recv_time: now,
            local_recv_time: now,
        };
        c.update(&[zero_rtt_pkt], Some(Bitrate::kbps(500)), None, now);
        assert_eq!(c.get_smoothed_rtt(), Some(Duration::ZERO));

        let late = now + Duration::from_millis(100);
        assert!(!c.trendline_hypothesis_valid(late));
        c.handle_timeout(None, late);
        assert_eq!(c.poll_timeout(), late + UPDATE_INTERVAL);
    }

    #[test]
    fn stale_overuse_expires_after_feedback_silence() {
        use crate::rtp_::DataSize;

        let now = Instant::now();
        let mut c = DelayController::new(Bitrate::kbps(500));
        let mut t_send = now;
        let mut t_recv = now;
        // Feed growing arrival delays across arrival groups to drive trendline into Overuse.
        for i in 0..40u64 {
            t_send += Duration::from_millis(20);
            t_recv += Duration::from_millis(30);
            let pkt = AckedPacket {
                seq_no: i.into(),
                size: DataSize::bytes(1200),
                local_send_time: t_send,
                remote_recv_time: t_recv,
                local_recv_time: t_recv + Duration::from_millis(20),
            };
            c.update(
                &[pkt],
                Some(Bitrate::kbps(500)),
                None,
                t_recv + Duration::from_millis(20),
            );
        }
        assert!(c.is_overusing(), "setup must reach Overuse");

        // After > 2s silence (libwebrtc kStreamTimeOut), the delay detector resets cleanly.
        let after_silence = t_recv + Duration::from_millis(2_100);
        c.handle_timeout(Some(Bitrate::kbps(100)), after_silence);
        assert!(
            !c.is_overusing(),
            "stale Overuse must reset after stream timeout"
        );

        // An update without a new delay observation must not re-fire the cleared Overuse.
        let before = c.last_estimate().unwrap();
        c.update(&[], Some(Bitrate::kbps(80)), None, after_silence);
        assert!(!c.is_overusing());
        assert!(c.last_estimate().unwrap() >= before);
    }

    #[test]
    fn overuse_persists_across_100ms_twcc_intervals_and_short_bufferbloat() {
        use crate::rtp_::DataSize;

        let now = Instant::now();
        let mut c = DelayController::new(Bitrate::kbps(500));
        let mut t_send = now;
        let mut t_recv = now;
        for i in 0..40u64 {
            t_send += Duration::from_millis(20);
            t_recv += Duration::from_millis(30);
            let pkt = AckedPacket {
                seq_no: i.into(),
                size: DataSize::bytes(1200),
                local_send_time: t_send,
                remote_recv_time: t_recv,
                local_recv_time: t_recv + Duration::from_millis(20),
            };
            c.update(
                &[pkt],
                Some(Bitrate::kbps(500)),
                None,
                t_recv + Duration::from_millis(20),
            );
        }
        assert!(c.is_overusing());

        // Normal 100 ms TWCC cadence and sub-2s bufferbloat spikes must not clear active Overuse.
        let last_twcc = t_recv + Duration::from_millis(20);
        for ms in [25, 50, 75, 100, 600, 1500] {
            c.handle_timeout(
                Some(Bitrate::kbps(500)),
                last_twcc + Duration::from_millis(ms),
            );
            assert!(
                c.is_overusing(),
                "Overuse must not reset during a {ms} ms gap (< 2s kStreamTimeOut)"
            );
        }
    }
}
