package com.nightsproject.pianovision

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

/** App-private on-device library. No model, metadata or camera data is uploaded. */
class ModelStore(context: Context) {
    data class Saved(val id: String, val name: String)
    private val dir = File(context.filesDir, "models").apply { mkdirs() }
    private val index = File(dir, "index.json")
    private val records = mutableListOf<Saved>()
    private var selected: String? = null

    init {
        if (index.exists()) {
            val json = JSONObject(index.readText())
            selected = json.optString("active_id").ifBlank { null }
            val a = json.getJSONArray("models")
            for (i in 0 until a.length()) {
                val item = a.getJSONObject(i)
                records.add(Saved(item.getString("id"), item.getString("name")))
            }
            records.removeAll { !modelFile(it.id).exists() || !configFile(it.id).exists() }
            if (records.none { it.id == selected }) selected = null
        }
        // Preserve the single-model app's previously imported weights on upgrade.
        val old = File(context.filesDir, "keynet_3.onnx")
        if (old.exists() && records.isEmpty()) {
            val saved = add("Previous model", old.readBytes())
            val oldSettings = File(context.filesDir, "keynet_3.json")
            if (oldSettings.exists()) updateSettings(saved.id, oldSettings.readBytes())
            select(saved.id)
            old.delete(); oldSettings.delete()
        }
    }

    fun list(): List<Saved> = records.toList()
    fun active(): Saved? = records.firstOrNull { it.id == selected }
    fun bytes(id: String): ByteArray { requireKnown(id); return modelFile(id).readBytes() }
    fun settings(id: String): ByteArray { requireKnown(id); return configFile(id).readBytes() }
    fun add(name: String, model: ByteArray, hands: Boolean = false): Saved {
        require(name.isNotBlank() && model.isNotEmpty())
        val saved = Saved(UUID.randomUUID().toString(), name.trim())
        modelFile(saved.id).writeBytes(model)
        configFile(saved.id).writeText(defaultConfig(hands))
        records.add(saved)
        persist()
        return saved
    }
    fun replace(id: String, model: ByteArray, hands: Boolean = false) {
        requireKnown(id); require(model.isNotEmpty())
        val tmp = File(dir, "$id.tmp")
        tmp.writeBytes(model)
        check(tmp.renameTo(modelFile(id))) { "Cannot replace saved model" }
        configFile(id).writeText(defaultConfig(hands))
    }
    fun rename(id: String, name: String) {
        requireKnown(id); require(name.isNotBlank())
        val position = records.indexOfFirst { it.id == id }
        records[position] = Saved(id, name.trim())
        persist()
    }
    fun updateSettings(id: String, bytes: ByteArray) {
        requireKnown(id)
        val config = JSONObject(String(bytes, Charsets.UTF_8))
        require(config.getInt("window") == 3)
        require(config.optString("representation") in setOf(
                    "full_keyboard_624x80_v1", "full_keyboard_624x80_roi3x3_30fps_v2") &&
                config.getInt("height") == Keyboard.modelHeight &&
                config.getInt("width") == Keyboard.modelWidth) { "Import full-keyboard settings" }
        val on = config.getDouble("threshold_on")
        val off = config.getDouble("threshold_off")
        require(off in 0.0..on && on <= 1.0)
        configFile(id).writeBytes(bytes)
    }
    fun select(id: String) { requireKnown(id); selected = id; persist() }
    fun delete(id: String) {
        requireKnown(id)
        modelFile(id).delete(); configFile(id).delete()
        records.removeAll { it.id == id }
        if (selected == id) selected = null
        persist()
    }
    private fun requireKnown(id: String) { require(records.any { it.id == id }) { "Unknown model" } }
    private fun modelFile(id: String) = File(dir, "$id.onnx")
    private fun configFile(id: String) = File(dir, "$id.json")
    private fun defaultConfig(hands: Boolean): String = JSONObject()
        .put("representation", "full_keyboard_624x80_roi3x3_30fps_v2")
        .put("window", 3).put("height", 80).put("width", 624)
        .put("threshold_on", 0.55).put("threshold_off", 0.35)
        .apply { if (hands) put("hand_features", "fingertip_proximity_88_presence_v1") }
        .toString()
    private fun persist() {
        val models = JSONArray()
        for (r in records) models.put(JSONObject().put("id", r.id).put("name", r.name))
        val json = JSONObject().put("active_id", selected ?: "").put("models", models)
        val tmp = File(dir, "index.tmp")
        tmp.writeText(json.toString())
        check(tmp.renameTo(index)) { "Cannot update model library" }
    }
}
