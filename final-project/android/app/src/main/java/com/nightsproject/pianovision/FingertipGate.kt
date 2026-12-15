package com.nightsproject.pianovision

/** Optional deployment-time guard for a two-input hand-guided model. */
object FingertipGate {
    const val MIN_PROXIMITY = .5f

    fun probability(visualProbability: Float, hints: FloatArray, key: Int): Float {
        require(hints.size == 89 && key in 0..87)
        return if (hints[88] >= .5f && hints[key] >= MIN_PROXIMITY)
            visualProbability else 0f
    }
}
