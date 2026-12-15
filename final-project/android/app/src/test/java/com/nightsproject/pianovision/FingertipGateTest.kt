package com.nightsproject.pianovision

import org.junit.Assert.assertEquals
import org.junit.Test

class FingertipGateTest {
    @Test fun missedHandsCannotCreatePresses() {
        val hints = FloatArray(89)
        assertEquals(0f, FingertipGate.probability(.99f, hints, 41), 0f)
    }

    @Test fun onlyNearbyFingertipsPermitTheModelProbability() {
        val hints = FloatArray(89)
        hints[88] = 1f
        hints[41] = .8f
        assertEquals(.92f, FingertipGate.probability(.92f, hints, 41), 0f)
        assertEquals(0f, FingertipGate.probability(.92f, hints, 42), 0f)
        hints[41] = .49f
        assertEquals(0f, FingertipGate.probability(.92f, hints, 41), 0f)
    }
}
