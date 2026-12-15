package com.nightsproject.pianovision

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PointF

/** Conservative rectangular auto estimate; returns null on ambiguous lighting or oblique views. */
object AutoCalibrator {
    fun find(frame: Bitmap): List<PointF>? {
        val width = frame.width; val height = frame.height
        val stride = 4
        var best: Pair<Int, IntRange>? = null
        for (y in height / 5 until height * 4 / 5 step 8) {
            val bright = BooleanArray(width / stride) { i -> Color.red(frame.getPixel(i * stride, y)) > 155 }
            // Close small cracks between adjacent white keys; long gaps invalidate a candidate.
            val good = BooleanArray(bright.size) { i ->
                val a = maxOf(0, i - 3); val b = minOf(bright.size, i + 4)
                (a until b).count { bright[it] } >= (b - a) * .64
            }
            var left = 0
            while (left < good.size) {
                if (!good[left]) { left++; continue }
                var right = left
                while (right < good.size && good[right]) right++
                if (right - left > width * .68 / stride && (best == null || right - left > best.second.count()))
                    best = y to (left..right)
                left = right
            }
        }
        val (whiteY, span) = best ?: return null
        val left = span.first * stride.toFloat()
        val right = minOf(width - 1f, span.last * stride.toFloat())
        val estimatedH = (right - left) / 8.0f
        val top = (whiteY - .60f * estimatedH).coerceAtLeast(0f)
        val bottom = (whiteY + .40f * estimatedH).coerceAtMost((height - 1).toFloat())
        if (bottom - top < 45 || left < 0 || right >= width) return null
        // The 88-key layout has 36 black keys. Do not silently accept another keyboard.
        val scanY = (top + (bottom - top) * .35f).toInt()
        val samples = 1248
        var runs = 0; var dark = false
        for (i in 0 until samples) {
            val x = (left + (right - left) * i / samples).toInt()
            val next = Color.red(frame.getPixel(x, scanY)) < 90
            if (next && !dark) runs++
            dark = next
        }
        if (runs !in 33..39) return null
        return listOf(PointF(left, top), PointF(right, top),
            PointF(right, bottom), PointF(left, bottom))
    }
}
