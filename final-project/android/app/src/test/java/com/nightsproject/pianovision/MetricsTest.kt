package com.nightsproject.pianovision

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class MetricsTest {
    @Test fun cameraRateTracksDeliveredFramesAndResetsOnNewStream() {
        val meter = CameraFrameRateMeter()
        assertNull(meter.fps())
        meter.record(1_000_000_000L)
        meter.record(1_033_333_333L)
        meter.record(1_066_666_666L)
        assertEquals(30.0, meter.fps()!!, .001)
        meter.record(1L) // Camera timestamps can restart with a new session.
        assertNull(meter.fps())
        meter.reset()
        assertNull(meter.fps())
    }

    @Test fun measuredThroughputAndLatencyAreFrozenAtStop() {
        val meter = PerformanceMeter()
        meter.reset("Imported video", "three-frame", 1_000_000_000L)
        meter.record(1_100_000_000L, 10_000_000L, 5_000_000L)
        meter.record(1_200_000_000L, 30_000_000L, 15_000_000L)
        val measured = meter.snapshot()
        assertEquals(2, measured.frames)
        assertEquals(10.0, measured.processedFps!!, 1e-6)
        assertEquals(10.0, measured.meanInferenceMs!!, 1e-6)
        assertEquals(15.0, measured.p95InferenceMs!!, 1e-6)
        assertEquals(20.0, measured.meanAnalysisMs!!, 1e-6)
        meter.freeze()
        meter.record(1_300_000_000L, 30_000_000L, 15_000_000L)
        assertEquals(2, meter.snapshot().frames)
    }

    @Test fun oneToOneMatchingAndDurationError() {
        val truth = listOf(TimedNote(60, 1.0, 1.5), TimedNote(64, 2.0, 2.5))
        val predictions = listOf(TimedNote(60, 1.08, 1.68),
            TimedNote(60, 1.09, 1.6), TimedNote(64, 2.12, 2.6))
        val result = NoteEvaluation.evaluate(predictions, truth)
        assertEquals(1, result.matched)
        assertEquals(2, result.falsePositives)
        assertEquals(1, result.missed)
        assertEquals(.4, result.f1, 1e-6)
        assertEquals(.1, result.meanDurationErrorSeconds!!, 1e-6)
        assertEquals(1, result.matchedPitches)
    }

    @Test fun missingPredictionsHaveZeroRecallAndNoDurationError() {
        val result = NoteEvaluation.evaluate(emptyList(), listOf(TimedNote(21, 0.1, .3)))
        assertEquals(0.0, result.recall, 1e-6)
        assertNull(result.meanDurationErrorSeconds)
    }
}
