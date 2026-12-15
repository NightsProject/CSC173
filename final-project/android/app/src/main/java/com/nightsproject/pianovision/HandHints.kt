package com.nightsproject.pianovision

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.PointF
import android.os.SystemClock
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import kotlin.math.exp
import kotlin.math.max

/** Same 89-value fingertip-to-key representation as training/pianovision/hands.py. */
class HandHints(context: Context) : AutoCloseable {
    data class TrackedHand(val side: HandSide, val points: List<PointF>, val keyProximity: FloatArray)
    data class Detection(val hints: FloatArray, val hands: List<TrackedHand>)

    private var lastTimestampMs = 0L
    val backend: String = "CPU"
    private val detector: HandLandmarker

    init {
        detector = HandLandmarker.createFromOptions(context,
            HandLandmarker.HandLandmarkerOptions.builder()
                .setBaseOptions(BaseOptions.builder()
                    .setModelAssetPath("hand_landmarker.task").build())
                .setRunningMode(RunningMode.VIDEO)
                .setNumHands(2)
                // Briefly weak presence/overlap should keep the fast video tracker active.
                .setMinHandPresenceConfidence(.35f)
                .setMinTrackingConfidence(.35f)
                .build())
    }

    fun detect(frame: Bitmap, corners: List<PointF> = emptyList()): Detection {
        val hints = FloatArray(89)
        // The caller supplies a bounded keyboard-area image at the chosen input width.
        val timestampMs = max(SystemClock.elapsedRealtimeNanos() / 1_000_000L, lastTimestampMs + 1)
        lastTimestampMs = timestampMs
        val result = detector.detectForVideo(BitmapImageBuilder(frame).build(), timestampMs)
        val transform = if (corners.size == 4) Matrix().apply {
            val src = FloatArray(8) { i -> if (i % 2 == 0) corners[i / 2].x else corners[i / 2].y }
            val dst = floatArrayOf(0f, 0f, 623f, 0f, 623f, 79f, 0f, 79f)
            require(setPolyToPoly(src, 0, dst, 0, 4))
        } else null
        val hands = mutableListOf<TrackedHand>()
        for ((handIndex, hand) in result.landmarks().withIndex()) {
            if (hand.size != 21) continue
            val points = hand.map { PointF(it.x() * frame.width, it.y() * frame.height) }
            val category = result.handedness().getOrNull(handIndex)?.maxByOrNull { it.score() }
            val side = if (category == null || category.score() < .6f) HandSide.UNKNOWN
                       else when (category.categoryName().lowercase()) {
                           "left" -> HandSide.LEFT
                           "right" -> HandSide.RIGHT
                           else -> HandSide.UNKNOWN
                       }
            val proximityByKey = FloatArray(88)
            hands.add(TrackedHand(side, points, proximityByKey))
            hints[88] = 1f
            if (transform == null) continue
            for (index in intArrayOf(4, 8, 12, 16, 20)) {
                val xy = floatArrayOf(points[index].x, points[index].y)
                transform.mapPoints(xy)
                val x = xy[0]
                val y = xy[1]
                if (x !in -16f..640f || y !in -16f..96f) continue
                for ((k, box) in Keyboard.boxes.withIndex()) {
                    val dx = max(max(box.l / 2f - x, x - box.r / 2f), 0f)
                    val dy = max(max(box.t / 2f - y, y - box.b / 2f), 0f)
                    val proximity = exp(-.5 * ((dx / 8f) * (dx / 8f) +
                        (dy / 8f) * (dy / 8f)))
                    proximityByKey[k] = max(proximityByKey[k], proximity.toFloat())
                    hints[k] = max(hints[k], proximityByKey[k])
                }
            }
        }
        return Detection(hints, hands)
    }

    override fun close() = detector.close()
}
