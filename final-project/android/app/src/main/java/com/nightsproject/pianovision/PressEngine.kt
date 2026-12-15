package com.nightsproject.pianovision

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.TensorInfo
import android.os.Build
import android.os.SystemClock
import org.json.JSONObject
import java.nio.FloatBuffer
import java.util.ArrayDeque
import kotlin.math.exp

class PressEngine : AutoCloseable {
    private companion object { const val MIN_NOTE_SECONDS = .03 }
    enum class Backend { XNNPACK, NNAPI, CPU }
    data class Note(val midi: Int, val start: Double, val end: Double,
                    val hand: HandSide = HandSide.UNKNOWN)
    private val history = ArrayDeque<FloatArray>()
    private val modelInput = FloatArray(3 * Keyboard.modelPixels)
    private val env = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var sessionOptions: OrtSession.SessionOptions? = null
    var preferredBackend = Backend.XNNPACK
    var activeBackend = Backend.CPU
        private set
    private var useHands = false
    private var on = .55f
    private var off = .35f
    var strictHandGate = false
        private set
    private val active = BooleanArray(88)
    private val activeHands = Array(88) { HandSide.UNKNOWN }
    private val started = DoubleArray(88)
    val notes = mutableListOf<Note>()
    var recording = false
        private set
    var lastInferenceNanos: Long? = null
        private set
    private var zero = 0L
    val ready: Boolean get() = session != null
    val requiresHandHints: Boolean get() = useHands
    private fun openSession(bytes: ByteArray, backend: Backend): Pair<OrtSession, OrtSession.SessionOptions?> {
        if (backend == Backend.CPU) return env.createSession(bytes) to null
        val options = OrtSession.SessionOptions()
        try {
            when (backend) {
                Backend.XNNPACK -> {
                    options.setIntraOpNumThreads(1)
                    options.addConfigEntry("session.intra_op.allow_spinning", "0")
                    // Leave CPU capacity for the concurrent MediaPipe hand tracker.
                    options.addXnnpack(mapOf("intra_op_num_threads" to
                        minOf(2, Runtime.getRuntime().availableProcessors()).toString()))
                }
                Backend.NNAPI -> {
                    require(Build.VERSION.SDK_INT >= 29) { "NNAPI needs Android 10 or newer" }
                    options.addNnapi()
                }
                Backend.CPU -> error("CPU handled above")
            }
            return env.createSession(bytes, options) to options
        } catch (e: Exception) {
            options.close()
            throw e
        }
    }
    fun loadModel(bytes: ByteArray) {
        val (candidate, candidateOptions) = try {
            openSession(bytes, preferredBackend)
        } catch (e: Exception) {
            if (preferredBackend == Backend.CPU) throw e
            openSession(bytes, Backend.CPU)
        }
        try {
            require(candidate.inputNames == setOf("frames") ||
                    candidate.inputNames == setOf("frames", "fingertips")) {
                "Expected frames, optionally with fingertip hints"
            }
            require(candidate.outputNames.contains("logits")) {
                "Import a full-keyboard 3-frame model with frames and logits tensors."
            }
            val shape = (candidate.inputInfo["frames"]?.info as? TensorInfo)?.shape
            require(shape != null && shape.size == 4 && shape[1] == 3L &&
                    (shape[0] <= 0L || shape[0] == 1L) &&
                    shape[2] == Keyboard.modelHeight.toLong() &&
                    shape[3] == Keyboard.modelWidth.toLong()) {
                "Expected frames [batch,3,80,624], got ${shape?.contentToString() ?: "missing"}. " +
                    "Import keynet_hands_3.onnx for a three-frame hand model."
            }
            val outputShape = (candidate.outputInfo["logits"]?.info as? TensorInfo)?.shape
            require(outputShape != null && outputShape.size == 2 &&
                    outputShape[1] == 88L) { "Expected output [1,88]" }
            if (candidate.inputNames.contains("fingertips")) {
                val hintsShape = (candidate.inputInfo["fingertips"]?.info as? TensorInfo)?.shape
                require(hintsShape != null && hintsShape.size == 2 &&
                        (hintsShape[0] <= 0L || hintsShape[0] == 1L) && hintsShape[1] == 89L) {
                    "Expected fingertips [batch,89], got ${hintsShape?.contentToString() ?: "missing"}"
                }
            }
        } catch (e: Exception) { candidate.close(); candidateOptions?.close(); throw e }
        session?.close(); sessionOptions?.close()
        session = candidate
        sessionOptions = candidateOptions
        activeBackend = if (candidateOptions == null) Backend.CPU else preferredBackend
        useHands = candidate.inputNames.contains("fingertips")
        strictHandGate = useHands
        active.fill(false); activeHands.fill(HandSide.UNKNOWN)
        history.clear(); lastInferenceNanos = null
    }
    fun loadSettings(bytes: ByteArray) {
        val config = JSONObject(String(bytes, Charsets.UTF_8))
        require(config.getInt("window") == 3) { "Import keynet_3.json" }
        require(config.optString("representation") in setOf(
                    "full_keyboard_624x80_v1", "full_keyboard_624x80_roi3x3_30fps_v2") &&
                config.getInt("height") == Keyboard.modelHeight &&
                config.getInt("width") == Keyboard.modelWidth) { "Import full-keyboard settings" }
        on = config.getDouble("threshold_on").toFloat()
        off = config.getDouble("threshold_off").toFloat()
        require(off in 0f..on && on <= 1f)
        require((config.optString("hand_features") == "fingertip_proximity_88_presence_v1") == useHands) {
            "The JSON settings must match this model's fingertip input"
        }
        strictHandGate = useHands && config.optBoolean("require_visible_fingertip", true)
    }
    fun unload() { stop(); session?.close(); sessionOptions?.close(); session = null; sessionOptions = null;
        useHands = false; strictHandGate = false
        active.fill(false); activeHands.fill(HandSide.UNKNOWN)
        history.clear(); lastInferenceNanos = null }
    fun start() {
        notes.clear(); active.fill(false); activeHands.fill(HandSide.UNKNOWN); history.clear()
        zero = SystemClock.elapsedRealtimeNanos()
        recording = true
    }
    fun stop(atSeconds: Double? = null) {
        if (!recording) return
        val t = atSeconds ?: (SystemClock.elapsedRealtimeNanos() - zero) / 1e9
        for (k in 0..87) if (active[k]) finish(k, t)
        active.fill(false); activeHands.fill(HandSide.UNKNOWN); recording = false
    }
    private fun finish(k: Int, t: Double) {
        if (t - started[k] >= MIN_NOTE_SECONDS)
            notes.add(Note(k + 21, started[k], t, activeHands[k]))
    }
    fun timelineNotes(): List<Note> {
        if (!recording) return notes.toList()
        val now = (SystemClock.elapsedRealtimeNanos() - zero) / 1e9
        return notes.toList() + (0..87).filter { active[it] }
            .map { Note(it + 21, started[it], now, activeHands[it]) }
    }
    fun analyze(frame: FloatArray, atSeconds: Double? = null,
                fingertipHints: FloatArray? = null,
                trackedHands: List<HandHints.TrackedHand> = emptyList()): BooleanArray {
        lastInferenceNanos = null
        val model = session ?: return active.copyOf()
        require(frame.size == Keyboard.modelPixels)
        history.addLast(frame)
        while (history.size > 3) history.removeFirst()
        if (history.size < 3) return active.copyOf()
        for ((t, previous) in history.withIndex())
            System.arraycopy(previous, 0, modelInput, t * Keyboard.modelPixels, Keyboard.modelPixels)
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(modelInput),
            longArrayOf(1, 3, Keyboard.modelHeight.toLong(), Keyboard.modelWidth.toLong()))
        tensor.use { input ->
            val hints = if (useHands) {
                require(fingertipHints?.size == 89) { "Hand model needs 89 fingertip hints" }
                fingertipHints
            } else null
            val extra = hints?.let { OnnxTensor.createTensor(env, FloatBuffer.wrap(it), longArrayOf(1, 89)) }
            try {
            val inferenceStart = SystemClock.elapsedRealtimeNanos()
            val feeds = if (extra != null) mapOf("frames" to input, "fingertips" to extra)
                        else mapOf("frames" to input)
            val result = model.run(feeds)
            lastInferenceNanos = SystemClock.elapsedRealtimeNanos() - inferenceStart
            result.use { output ->
                @Suppress("UNCHECKED_CAST")
                val logits = output[0].value as Array<FloatArray>
                val now = atSeconds ?: (SystemClock.elapsedRealtimeNanos() - zero) / 1e9
                require(logits.size == 1 && logits[0].size == 88) { "Expected 88 output key logits" }
                for (k in 0..87) {
                    val modelProbability = (1.0 / (1.0 + exp(-logits[0][k].toDouble()))).toFloat()
                    val probability = if (strictHandGate && useHands)
                        FingertipGate.probability(modelProbability, hints!!, k)
                        else modelProbability
                    if (!active[k] && probability >= on) {
                        active[k] = true; started[k] = now
                        activeHands[k] = HandAttribution.choose(trackedHands.map {
                            it.side to it.keyProximity[k] })
                    } else if (active[k] && probability < off) {
                        if (recording) finish(k, now)
                        active[k] = false; activeHands[k] = HandSide.UNKNOWN
                    } else if (active[k] && activeHands[k] == HandSide.UNKNOWN) {
                        activeHands[k] = HandAttribution.choose(trackedHands.map {
                            it.side to it.keyProximity[k] })
                    }
                }
            }
            } finally { extra?.close() }
        }
        return active.copyOf()
    }
    override fun close() { session?.close(); sessionOptions?.close() }
}
