package com.nightsproject.pianovision

/** Retains one last visible hand through an occasional empty or late detector result. */
class RecentHandObservation<T> {
    private data class Sample<T>(val value: T, val capturedNs: Long, val completedNs: Long,
                                 val width: Int, val height: Int)
    private var epoch = 0L
    private var lastVisible: Sample<T>? = null

    @Synchronized fun generation(): Long = epoch

    @Synchronized fun clear() {
        epoch++
        lastVisible = null
    }

    @Synchronized fun observe(value: T?, capturedNs: Long, completedNs: Long,
                              width: Int, height: Int, generation: Long) {
        if (generation == epoch && value != null && completedNs >= capturedNs) {
            lastVisible = Sample(value, capturedNs, completedNs, width, height)
        }
    }

    @Synchronized fun recent(nowNs: Long, width: Int, height: Int,
                             maxCaptureAgeNs: Long, maxResultAgeNs: Long): T? {
        val item = lastVisible ?: return null
        if (item.width != width || item.height != height ||
            nowNs - item.capturedNs !in 0L..maxCaptureAgeNs ||
            nowNs - item.completedNs !in 0L..maxResultAgeNs) return null
        return item.value
    }
}
