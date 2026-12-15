package com.nightsproject.pianovision

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class RecentHandObservationTest {
    @Test fun briefMissDoesNotBlankTheLastVisibleHand() {
        val cache = RecentHandObservation<String>()
        val generation = cache.generation()
        cache.observe("left", 1_000L, 1_200L, 960, 540, generation)
        cache.observe(null, 1_250L, 1_300L, 960, 540, generation)
        assertEquals("left", cache.recent(1_350L, 960, 540, 500L, 350L))
        assertNull(cache.recent(1_650L, 960, 540, 500L, 350L))
    }

    @Test fun oldResultsCannotRestoreHandsAfterRecalibration() {
        val cache = RecentHandObservation<String>()
        val old = cache.generation()
        cache.clear()
        cache.observe("old", 100L, 200L, 960, 540, old)
        assertNull(cache.recent(250L, 960, 540, 500L, 350L))
        cache.observe("new", 200L, 250L, 960, 540, cache.generation())
        assertNull(cache.recent(280L, 640, 360, 500L, 350L))
    }
}
