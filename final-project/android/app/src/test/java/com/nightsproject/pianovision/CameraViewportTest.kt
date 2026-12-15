package com.nightsproject.pianovision

import org.junit.Assert.assertEquals
import org.junit.Test

class CameraViewportTest {
    @Test fun wideScreenUsesTheSameCropForDrawingAndCalibration() {
        val mapping = CameraViewport.centerCrop(1280, 640, 1600, 900)
        assertEquals(.8f, mapping.scale, .0001f)
        assertEquals(0f, mapping.offsetX, .0001f)
        assertEquals(-40f, mapping.offsetY, .0001f)
        assertEquals(50f, mapping.imageY(0f), .0001f)
        assertEquals(850f, mapping.imageY(640f), .0001f)
        assertEquals(800f, mapping.imageX(640f), .0001f)
    }
}
