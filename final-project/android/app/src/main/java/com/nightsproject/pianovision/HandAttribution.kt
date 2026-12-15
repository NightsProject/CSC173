package com.nightsproject.pianovision

enum class HandSide { LEFT, RIGHT, UNKNOWN }

/** Assign a press only when one recognized hand has a clearly nearer fingertip. */
object HandAttribution {
    fun choose(candidates: List<Pair<HandSide, Float>>): HandSide {
        val left = candidates.filter { it.first == HandSide.LEFT }.maxOfOrNull { it.second } ?: 0f
        val right = candidates.filter { it.first == HandSide.RIGHT }.maxOfOrNull { it.second } ?: 0f
        if (maxOf(left, right) < .35f || kotlin.math.abs(left - right) < .08f)
            return HandSide.UNKNOWN
        return if (left > right) HandSide.LEFT else HandSide.RIGHT
    }
}
