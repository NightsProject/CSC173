package com.nightsproject.pianovision

/** Mapping shared by the CENTER_CROP preview, key overlay, and calibration taps. */
data class CameraViewport(val scale: Float, val offsetX: Float, val offsetY: Float) {
    fun imageX(viewX: Float) = (viewX - offsetX) / scale
    fun imageY(viewY: Float) = (viewY - offsetY) / scale

    companion object {
        fun centerCrop(viewWidth: Int, viewHeight: Int, imageWidth: Int, imageHeight: Int): CameraViewport {
            require(viewWidth > 0 && viewHeight > 0 && imageWidth > 0 && imageHeight > 0)
            val scale = maxOf(viewWidth / imageWidth.toFloat(), viewHeight / imageHeight.toFloat())
            return CameraViewport(scale,
                (viewWidth - imageWidth * scale) / 2f,
                (viewHeight - imageHeight * scale) / 2f)
        }
    }
}
