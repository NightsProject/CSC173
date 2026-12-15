package com.nightsproject.pianovision

import java.util.ArrayDeque
import kotlin.math.ceil

/** Wall-clock throughput and per-frame timings. All values are measured, never inferred from source FPS. */
class PerformanceMeter {
    data class Snapshot(
        val source: String,
        val model: String,
        val frames: Int,
        val elapsedSeconds: Double,
        val processedFps: Double?,
        val inferenceSamples: Int,
        val meanInferenceMs: Double?,
        val p95InferenceMs: Double?,
        val meanAnalysisMs: Double?,
        val p95AnalysisMs: Double?
    )

    private var source = "Live camera"
    private var model = "No model"
    private var startNs = 0L
    private var lastNs = 0L
    private var frames = 0
    private var inferenceCount = 0
    private var inferenceTotalMs = 0.0
    private var analysisTotalMs = 0.0
    private var frozen = false
    // A bounded recent window is enough to show a useful p95 without retaining a long video's timings.
    private val inferenceRecent = ArrayDeque<Double>()
    private val analysisRecent = ArrayDeque<Double>()

    @Synchronized fun reset(source: String, model: String, nowNs: Long) {
        this.source = source
        this.model = model
        startNs = nowNs
        lastNs = nowNs
        frames = 0
        inferenceCount = 0
        inferenceTotalMs = 0.0
        analysisTotalMs = 0.0
        inferenceRecent.clear()
        analysisRecent.clear()
        frozen = false
    }

    @Synchronized fun record(completedNs: Long, analysisNs: Long, inferenceNs: Long?) {
        if (frozen) return
        require(analysisNs >= 0 && (inferenceNs == null || inferenceNs >= 0))
        if (startNs == 0L) startNs = completedNs
        lastNs = completedNs
        frames++
        val analysisMs = analysisNs / 1_000_000.0
        analysisTotalMs += analysisMs
        addRecent(analysisRecent, analysisMs)
        if (inferenceNs != null) {
            inferenceCount++
            val inferenceMs = inferenceNs / 1_000_000.0
            inferenceTotalMs += inferenceMs
            addRecent(inferenceRecent, inferenceMs)
        }
    }

    @Synchronized fun freeze() { frozen = true }

    @Synchronized fun snapshot(): Snapshot {
        val elapsed = if (frames == 0) 0.0 else (lastNs - startNs).coerceAtLeast(1L) / 1e9
        return Snapshot(source, model, frames, elapsed,
            if (frames < 2) null else frames / elapsed,
            inferenceCount,
            if (inferenceCount == 0) null else inferenceTotalMs / inferenceCount,
            p95(inferenceRecent),
            if (frames == 0) null else analysisTotalMs / frames,
            p95(analysisRecent))
    }

    private fun addRecent(queue: ArrayDeque<Double>, value: Double) {
        queue.addLast(value)
        if (queue.size > 600) queue.removeFirst()
    }

    private fun p95(queue: ArrayDeque<Double>): Double? {
        if (queue.isEmpty()) return null
        val sorted = queue.sorted()
        return sorted[(ceil(.95 * sorted.size).toInt() - 1).coerceAtLeast(0)]
    }
}

/** Rate of camera frames delivered to the analyzer, based on their capture timestamps. */
class CameraFrameRateMeter {
    private val recent = ArrayDeque<Long>()

    @Synchronized fun reset() { recent.clear() }

    @Synchronized fun record(timestampNs: Long) {
        if (recent.isNotEmpty() && timestampNs <= recent.last()) recent.clear()
        recent.addLast(timestampNs)
        while (recent.size > 2 && timestampNs - recent.first() > 2_000_000_000L)
            recent.removeFirst()
    }

    @Synchronized fun fps(): Double? = if (recent.size < 2) null else
        (recent.size - 1) * 1_000_000_000.0 / (recent.last() - recent.first())
}

data class TimedNote(val midi: Int, val start: Double, val end: Double) {
    init { require(midi in 21..108 && start.isFinite() && end.isFinite() && start >= 0 && end > start) }
}

/** Same-pitch, one-to-one onset matching with the notebook's ±100 ms tolerance. */
object NoteEvaluation {
    data class Result(
        val referenceNotes: Int,
        val predictedNotes: Int,
        val matched: Int,
        val falsePositives: Int,
        val missed: Int,
        val precision: Double,
        val recall: Double,
        val f1: Double,
        val meanDurationErrorSeconds: Double?,
        val referencePitches: Int,
        val matchedPitches: Int
    )

    fun evaluate(predicted: List<TimedNote>, reference: List<TimedNote>, toleranceSeconds: Double = .1): Result {
        require(reference.isNotEmpty()) { "Ground truth contains no notes" }
        require(toleranceSeconds > 0)
        data class Candidate(val distance: Double, val prediction: Int, val truth: Int)
        val byPitch = reference.indices.groupBy { reference[it].midi }
        val candidates = ArrayList<Candidate>()
        for ((pi, note) in predicted.withIndex()) {
            for (ri in byPitch[note.midi].orEmpty()) {
                val delta = kotlin.math.abs(note.start - reference[ri].start)
                if (delta <= toleranceSeconds + 1e-9) candidates.add(Candidate(delta, pi, ri))
            }
        }
        candidates.sortWith(compareBy<Candidate> { it.distance }.thenBy { it.prediction }.thenBy { it.truth })
        val usedPred = BooleanArray(predicted.size)
        val usedTruth = BooleanArray(reference.size)
        val matchedPitches = mutableSetOf<Int>()
        var matched = 0
        var durationError = 0.0
        for (pair in candidates) {
            if (usedPred[pair.prediction] || usedTruth[pair.truth]) continue
            usedPred[pair.prediction] = true
            usedTruth[pair.truth] = true
            matched++
            val p = predicted[pair.prediction]
            val t = reference[pair.truth]
            durationError += kotlin.math.abs((p.end - p.start) - (t.end - t.start))
            matchedPitches.add(t.midi)
        }
        val fp = predicted.size - matched
        val fn = reference.size - matched
        val precision = if (predicted.isEmpty()) 0.0 else matched.toDouble() / predicted.size
        val recall = matched.toDouble() / reference.size
        val f1 = if (2 * matched + fp + fn == 0) 0.0 else 2.0 * matched / (2 * matched + fp + fn)
        return Result(reference.size, predicted.size, matched, fp, fn, precision, recall, f1,
            if (matched == 0) null else durationError / matched,
            reference.map { it.midi }.toSet().size, matchedPitches.size)
    }
}
