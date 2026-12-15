package com.nightsproject.pianovision

import kotlin.math.max
import kotlin.math.roundToInt

/** Basic editable score. Separate treble/bass parts, each with enough voices for overlaps. */
object MusicXml {
    private const val divisions = 480
    private data class Event(val midi: Int, val start: Int, val end: Int, val voice: Int)
    private fun pitch(midi: Int): String {
        val steps = arrayOf("C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B")
        val alter = if (midi % 12 in setOf(1, 3, 6, 8, 10)) "<alter>1</alter>" else ""
        return "<pitch><step>${steps[midi % 12]}</step>$alter<octave>${midi / 12 - 1}</octave></pitch>"
    }
    private fun voices(notes: List<PressEngine.Note>, bpm: Int): List<Event> {
        val ends = mutableListOf<Int>()
        val unit = divisions / 4 // quantize to nearest sixteenth
        return notes.sortedWith(compareBy({ it.start }, { it.midi })).map { n ->
            val start = max(0, (n.start * bpm / 60 * divisions / unit).roundToInt() * unit)
            val end = max(start + unit, (n.end * bpm / 60 * divisions / unit).roundToInt() * unit)
            val free = ends.indexOfFirst { it <= start }
            val voice = if (free < 0) { ends.add(end); ends.lastIndex }
                        else { ends[free] = end; free }
            Event(n.midi, start, end, voice + 1)
        }
    }
    fun generate(notes: List<PressEngine.Note>, bpm: Int, beats: Int, beatType: Int): String {
        require(bpm in 30..300 && beats in 1..12 && beatType in listOf(2, 4, 8))
        val parts = listOf(voices(notes.filter { it.midi >= 60 }, bpm),
                           voices(notes.filter { it.midi < 60 }, bpm))
        val bar = divisions * beats * 4 / beatType
        val maxEnd = parts.flatten().maxOfOrNull { it.end } ?: bar
        val bars = max(1, (maxEnd + bar - 1) / bar)
        val xml = StringBuilder("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n")
        xml.append("<!DOCTYPE score-partwise  PUBLIC \"-//Recordare//DTD MusicXML 4.0 Partwise//EN\" \"http://www.musicxml.org/dtds/partwise.dtd\">\n")
        xml.append("<score-partwise version=\"4.0\"><work><work-title>Silent piano transcription</work-title></work>")
        xml.append("<movement-title>Silent piano transcription</movement-title><identification><creator type=\"composer\">Piano Vision</creator></identification>")
        xml.append("<part-list><score-part id=\"P1\"><part-name>Right Hand</part-name></score-part>")
        xml.append("<score-part id=\"P2\"><part-name>Left Hand</part-name></score-part></part-list>")
        for ((partIndex, events) in parts.withIndex()) {
            xml.append("<part id=\"P${partIndex + 1}\">")
            for (barIndex in 0 until bars) {
                xml.append("<measure number=\"${barIndex + 1}\">")
                if (barIndex == 0) {
                    xml.append("<attributes><divisions>$divisions</divisions><key><fifths>0</fifths></key>")
                    xml.append("<time><beats>$beats</beats><beat-type>$beatType</beat-type></time>")
                    val sign = if (partIndex == 0) "G" else "F"
                    val line = if (partIndex == 0) 2 else 4
                    xml.append("<clef><sign>$sign</sign><line>$line</line></clef></attributes>")
                    if (partIndex == 0) xml.append("<direction><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>$bpm</per-minute></metronome></direction-type><sound tempo=\"$bpm\"/></direction>")
                }
                val from = barIndex * bar
                val barEnd = from + bar
                val voiceIds = (1..max(1, (events.maxOfOrNull { it.voice } ?: 1)))
                for ((voiceIndex, voice) in voiceIds.withIndex()) {
                    if (voiceIndex > 0) xml.append("<backup><duration>$bar</duration></backup>")
                    var position = from
                    for (e in events.filter { it.voice == voice && it.start < barEnd && eEnd(it) > from }.sortedBy { it.start }) {
                        val s = max(from, e.start)
                        val end = minOf(barEnd, e.end)
                        if (s > position) rest(xml, s - position, voice)
                        writeDuration(xml, end - s, voice, e.midi,
                                      tieFrom = (e.start < from), tieTo = (e.end > barEnd))
                        position = end
                    }
                    if (position < barEnd) rest(xml, barEnd - position, voice)
                }
                xml.append("</measure>")
            }
            xml.append("</part>")
        }
        return xml.append("</score-partwise>").toString()
    }
    private fun eEnd(event: Event) = event.end
    private fun rest(xml: StringBuilder, duration: Int, voice: Int) {
        writeDuration(xml, duration, voice, null, false, false)
    }
    private fun writeDuration(xml: StringBuilder, duration: Int, voice: Int,
                              midi: Int?, tieFrom: Boolean, tieTo: Boolean) {
        val values = listOf(
            Triple(1920, "whole", false), Triple(1440, "half", true),
            Triple(960, "half", false), Triple(720, "quarter", true),
            Triple(480, "quarter", false), Triple(360, "eighth", true),
            Triple(240, "eighth", false), Triple(180, "16th", true),
            Triple(120, "16th", false)
        )
        var remaining = duration
        var index = 0
        while (remaining > 0) {
            val (n, type, dotted) = values.first { it.first <= remaining }
            remaining -= n
            val back = midi != null && (tieFrom || index > 0)
            val forward = midi != null && (tieTo || remaining > 0)
            xml.append("<note>")
            if (midi == null) xml.append("<rest/>") else xml.append(pitch(midi))
            xml.append("<duration>$n</duration><voice>$voice</voice><type>$type</type>")
            if (dotted) xml.append("<dot/>")
            if (back) xml.append("<tie type=\"stop\"/>")
            if (forward) xml.append("<tie type=\"start\"/>")
            if (back || forward) {
                xml.append("<notations>")
                if (back) xml.append("<tied type=\"stop\"/>")
                if (forward) xml.append("<tied type=\"start\"/>")
                xml.append("</notations>")
            }
            xml.append("</note>")
            index++
        }
    }
}
