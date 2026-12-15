package com.nightsproject.pianovision

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PointF
import kotlin.math.roundToInt

object Keyboard {
    const val width = 1248
    const val height = 160
    const val modelWidth = 624
    const val modelHeight = 80
    const val modelPixels = modelWidth * modelHeight
    private val black = setOf(1, 3, 6, 8, 10)
    private val grayPaint = Paint(Paint.FILTER_BITMAP_FLAG).apply {
        // Match OpenCV's BGR2GRAY weights in the Colab preparation cell.
        val matrix = ColorMatrix(floatArrayOf(
            .299f, .587f, .114f, 0f, 0f,
            .299f, .587f, .114f, 0f, 0f,
            .299f, .587f, .114f, 0f, 0f,
            0f, 0f, 0f, 1f, 0f))
        colorFilter = ColorMatrixColorFilter(matrix)
    }
    private val pixelBuffer = IntArray(modelPixels)
    data class Box(val l: Int, val t: Int, val r: Int, val b: Int)
    val boxes: List<Box> = buildList {
        var whiteIndex = 0
        val step = width / 52f
        for (midi in 21..108) {
            if (midi % 12 in black) {
                val x = whiteIndex * step
                add(Box((x - step * .35f).roundToInt(), 0,
                    (x + step * .35f).roundToInt(), (height * .73f).roundToInt()))
            } else {
                val x = whiteIndex * step
                add(Box(x.roundToInt(), (height * .34f).roundToInt(),
                    (x + step).roundToInt(), height))
                whiteIndex++
            }
        }
        check(whiteIndex == 52 && size == 88)
    }

    fun rectified(frame: Bitmap, corners: List<PointF>): Bitmap {
        require(corners.size == 4)
        val src = FloatArray(8) { i -> if (i % 2 == 0) corners[i / 2].x else corners[i / 2].y }
        val dst = floatArrayOf(0f, 0f, (modelWidth - 1).toFloat(), 0f,
            (modelWidth - 1).toFloat(), (modelHeight - 1).toFloat(),
            0f, (modelHeight - 1).toFloat())
        val transform = Matrix()
        require(transform.setPolyToPoly(src, 0, dst, 0, 4)) { "Corners are invalid" }
        val output = Bitmap.createBitmap(modelWidth, modelHeight, Bitmap.Config.ARGB_8888)
        Canvas(output).drawBitmap(frame, transform, grayPaint)
        return output
    }

    @Synchronized
    fun modelFrame(frame: Bitmap): FloatArray {
        require(frame.width == modelWidth && frame.height == modelHeight)
        frame.getPixels(pixelBuffer, 0, modelWidth, 0, 0, modelWidth, modelHeight)
        val result = FloatArray(modelPixels)
        for (i in result.indices) result[i] = Color.red(pixelBuffer[i]) / 255f
        return result
    }

    fun label(midi: Int): String {
        val names = arrayOf("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")
        return names[midi % 12] + (midi / 12 - 1)
    }
}
