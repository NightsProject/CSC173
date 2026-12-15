package com.nightsproject.pianovision

import org.junit.Assert.assertEquals
import org.junit.Test

class HandAttributionTest {
    @Test fun assignsAKeyToTheClearlyNearestRecognizedHand() {
        assertEquals(HandSide.LEFT, HandAttribution.choose(listOf(
            HandSide.LEFT to .90f, HandSide.RIGHT to .20f)))
        assertEquals(HandSide.RIGHT, HandAttribution.choose(listOf(
            HandSide.LEFT to .15f, HandSide.RIGHT to .80f)))
    }

    @Test fun keepsAmbiguousOrFarAwayPressesUnknown() {
        assertEquals(HandSide.UNKNOWN, HandAttribution.choose(listOf(
            HandSide.LEFT to .70f, HandSide.RIGHT to .68f)))
        assertEquals(HandSide.UNKNOWN, HandAttribution.choose(listOf(
            HandSide.LEFT to .20f, HandSide.RIGHT to .10f)))
        assertEquals(HandSide.UNKNOWN, HandAttribution.choose(listOf(
            HandSide.UNKNOWN to .95f)))
    }
}
