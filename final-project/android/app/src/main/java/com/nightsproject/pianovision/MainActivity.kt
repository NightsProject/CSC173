package com.nightsproject.pianovision

import android.Manifest
import android.app.AlertDialog
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.Rect
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.util.Size
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import android.provider.OpenableColumns
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : ComponentActivity() {
    private val worker = Executors.newSingleThreadExecutor()
    private val handWorker = Executors.newSingleThreadExecutor()
    private val performance = PerformanceMeter()
    private val cameraRate = CameraFrameRateMeter()
    private val handRate = CameraFrameRateMeter()
    @Volatile private var lastMetricsUiNs = 0L
    private val previewUiPending = AtomicBoolean(false)
    private var lastPreviewUiNs = 0L
    @Volatile private var showHandSkeleton = true
    @Volatile private var detectedHands = 0
    @Volatile private var eligibleKeys = 0
    @Volatile private var rawHands = 0
    @Volatile private var handBackend = "—"
    @Volatile private var handLatencyMs: Double? = null
    @Volatile private var handRetryAfterNs = 0L
    @Volatile private var handInputWidth = 480
    private var handDetector: HandHints? = null // Hand worker thread only.
    private val handPending = AtomicBoolean(false)
    private var lastHandRequestNs = 0L // Camera analyzer thread only.
    private val handObservations = RecentHandObservation<HandHints.Detection>()
    @Volatile private var frameSize = "—"
    private val missingHandHints = FloatArray(89)
    private lateinit var engine: PressEngine
    private lateinit var modelStore: ModelStore
    private var replacingId: String? = null
    private lateinit var preview: ImageView
    private lateinit var overlay: Overlay
    private lateinit var roll: PianoRoll
    private lateinit var status: TextView
    private lateinit var modeLabel: TextView
    private lateinit var topBar: View
    private lateinit var timelinePanel: View
    private lateinit var controlsPanel: View
    private lateinit var timelineToggle: Button
    private lateinit var controlsToggle: Button
    private lateinit var recordButton: Button
    private lateinit var calibrationHint: TextView
    private lateinit var calibrationCancel: Button
    private var timelineVisible = true
    private var controlsVisible = true
    private var compactToolbar = false
    private lateinit var modelBadge: TextView
    private lateinit var metricsBadge: TextView
    private lateinit var tempo: EditText
    private lateinit var meter: EditText
    private var latest: Bitmap? = null
    private var corners: List<PointF> = emptyList()
    private val taps = mutableListOf<PointF>()
    private var calibrating = false
    private var pendingXml = ""
    private var pendingJson = ""
    private var pendingReport = ""
    private val cameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else status.text = "Camera permission is needed for the live view"
    }
    private val modelPicker = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) { replacingId = null; return@registerForActivityResult }
        if (uri != null) try {
            val bytes = contentResolver.openInputStream(uri)!!.use { it.readBytes() }
            synchronized(engine) { engine.stop(); engine.loadModel(bytes) }
            val replaced = replacingId
            val saved = if (replaced == null) modelStore.add(importName(uri), bytes, engine.requiresHandHints)
                        else { modelStore.replace(replaced, bytes, engine.requiresHandHints); modelStore.list().first { it.id == replaced } }
            modelStore.select(saved.id)
            synchronized(engine) { engine.loadSettings(modelStore.settings(saved.id)) }
            status.text = "Active model: ${saved.name}. Import its matching .json thresholds in Settings."
            refreshModelBadge()
            resetMeasurement("Live camera")
        } catch (e: Exception) {
            // A rejected ONNX import leaves the previous session untouched.
            status.text = "Model import failed: ${e.message}"
        } finally { replacingId = null }
    }
    private val configPicker = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) try {
            val active = requireNotNull(modelStore.active()) { "Select a model first" }
            val bytes = contentResolver.openInputStream(uri)!!.use { it.readBytes() }
            synchronized(engine) { engine.loadSettings(bytes) }
            modelStore.updateSettings(active.id, bytes)
            status.text = "Thresholds updated for ${active.name}"
            resetMeasurement("Live camera")
        } catch (e: Exception) { status.text = "Settings import failed: ${e.message}" }
    }
    private val xmlSaver = registerForActivityResult(ActivityResultContracts.CreateDocument("application/vnd.recordare.musicxml+xml")) { uri ->
        if (uri != null) { contentResolver.openOutputStream(uri)?.use { it.write(pendingXml.toByteArray()) }; status.text = "MusicXML saved" }
    }
    private val jsonSaver = registerForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
        if (uri != null) { contentResolver.openOutputStream(uri)?.use { it.write(pendingJson.toByteArray()) }; status.text = "Raw timestamps saved" }
    }
    private val reportSaver = registerForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
        if (uri != null) try {
            contentResolver.openOutputStream(uri)!!.use { it.write(pendingReport.toByteArray(Charsets.UTF_8)) }
            status.text = "Measurement report saved"
        } catch (e: Exception) { status.text = "Could not save report: ${e.message}" }
    }
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        handInputWidth = getPreferences(MODE_PRIVATE).getInt("hand_input_width", 480)
        engine = PressEngine()
        engine.preferredBackend = runCatching {
            PressEngine.Backend.valueOf(getPreferences(MODE_PRIVATE)
                .getString("inference_backend", "XNNPACK")!!)
        }.getOrDefault(PressEngine.Backend.XNNPACK)
        modelStore = ModelStore(this)
        try {
            modelStore.active()?.let { saved -> synchronized(engine) {
                engine.loadModel(modelStore.bytes(saved.id))
                engine.loadSettings(modelStore.settings(saved.id))
            } }
        } catch (_: Exception) { /* UI offers model re-import */ }
        timelineVisible = getPreferences(MODE_PRIVATE).getBoolean("timeline_visible", true)
        controlsVisible = getPreferences(MODE_PRIVATE).getBoolean("controls_visible", true)
        buildUi()
        resetMeasurement("Live camera")
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
            startCamera()
        else cameraPermission.launch(Manifest.permission.CAMERA)
    }
    private fun dp(value: Int): Int = (value * resources.displayMetrics.density + .5f).toInt()

    private fun shape(fill: Int, border: Int = fill, radius: Int = 16): android.graphics.drawable.GradientDrawable =
        android.graphics.drawable.GradientDrawable().apply {
            cornerRadius = dp(radius).toFloat()
            setColor(fill)
            setStroke(dp(1), border)
        }

    private fun action(label: String, fill: Int, foreground: Int, onClick: () -> Unit): Button =
        Button(this).apply {
            text = label
            isAllCaps = false
            textSize = 13f
            setTextColor(foreground)
            typeface = android.graphics.Typeface.DEFAULT_BOLD
            minHeight = 0
            minimumHeight = 0
            elevation = 0f
            setPadding(dp(10), 0, dp(10), 0)
            background = android.graphics.drawable.RippleDrawable(
                android.content.res.ColorStateList.valueOf(0x55ffffff),
                shape(fill, if (fill == 0xff182a40.toInt()) 0xff31435d.toInt() else fill, 12), null)
            setOnClickListener { onClick() }
        }

    private fun report(message: String) {
        status.text = message
        if (!controlsVisible || calibrating) Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
    }

    private fun refreshFloatingPanels() {
        if (!::timelinePanel.isInitialized) return
        timelinePanel.visibility = if (timelineVisible && !calibrating) View.VISIBLE else View.GONE
        controlsPanel.visibility = if (controlsVisible && !calibrating) View.VISIBLE else View.GONE
        topBar.visibility = if (calibrating) View.GONE else View.VISIBLE
        calibrationHint.visibility = if (calibrating) View.VISIBLE else View.GONE
        calibrationCancel.visibility = if (calibrating) View.VISIBLE else View.GONE
        timelineToggle.text = if (compactToolbar) {
            if (timelineVisible) "Notes ✓" else "Notes ○"
        } else if (timelineVisible) "Timeline ON" else "Timeline OFF"
        controlsToggle.text = if (compactToolbar) {
            if (controlsVisible) "Panel ✓" else "Panel ○"
        } else if (controlsVisible) "Controls ON" else "Controls OFF"
    }

    private fun refreshRecordButton() {
        if (::recordButton.isInitialized) recordButton.text = when {
            engine.recording -> "■ Stop"
            compactToolbar -> "● Rec"
            else -> "● Record"
        }
    }

    private fun setCalibrating(active: Boolean) {
        calibrating = active
        if (!active) { taps.clear(); overlay.calibration = emptyList(); overlay.invalidate() }
        refreshFloatingPanels()
    }

    private fun autoAlignKeyboard() {
        val found = latest?.let { AutoCalibrator.find(it) }
        if (found == null) report("Auto alignment uncertain · mark four corners")
        else {
            setCalibrating(false)
            saveCorners(found)
            report("Auto aligned · check the labels")
        }
    }

    private fun markCorners() {
        if (engine.recording) stopRecording()
        taps.clear(); corners = emptyList()
        handObservations.clear()
        resetHandDetector()
        overlay.corners = emptyList(); overlay.calibration = emptyList(); overlay.invalidate()
        setCalibrating(true)
        report("Tap top-left, top-right, bottom-right, bottom-left")
    }

    private fun showCalibrationMenu() {
        AlertDialog.Builder(this).setTitle("Keyboard alignment")
            .setItems(arrayOf("Auto align", "Mark four corners")) { _, selected ->
                if (selected == 0) autoAlignKeyboard() else markCorners()
            }.setNegativeButton("Cancel", null).show()
    }

    private fun startRecording() {
        if (engine.recording) return
        if (!engine.ready || corners.size != 4) {
            report("Import a model and align the keyboard first")
            return
        }
        resetMeasurement("Live recording")
        synchronized(engine) { engine.start() }
        roll.notes = emptyList(); roll.invalidate()
        refreshRecordButton()
        report("Recording silent key events")
    }

    private fun stopRecording() {
        synchronized(engine) { engine.stop() }
        performance.freeze()
        updateMetricsBadge()
        roll.notes = engine.notes.toList(); roll.invalidate()
        refreshRecordButton()
        report("${engine.notes.size} notes captured")
    }

    private fun buildUi() {
        val ink = 0xffeef5ff.toInt()
        val muted = 0xff9fb4cf.toInt()
        val panel = 0x99131e30.toInt()
        val soft = 0xbb182a40.toInt()
        val cyan = 0xff66dbff.toInt()
        val mint = 0xff65e5bd.toInt()
        compactToolbar = resources.displayMetrics.widthPixels < dp(640)
        val root = FrameLayout(this).apply { setBackgroundColor(Color.BLACK) }
        preview = ImageView(this).apply {
            scaleType = ImageView.ScaleType.CENTER_CROP
            setBackgroundColor(Color.BLACK)
            contentDescription = "Full-screen live keyboard camera"
        }
        overlay = Overlay(this)
        root.addView(preview, FrameLayout.LayoutParams(-1, -1))
        root.addView(overlay, FrameLayout.LayoutParams(-1, -1))
        overlay.setOnTouchListener { _, event ->
            if (!calibrating) return@setOnTouchListener false
            if (event.action != MotionEvent.ACTION_UP) return@setOnTouchListener true
            val frame = latest ?: return@setOnTouchListener true
            val mapping = CameraViewport.centerCrop(preview.width, preview.height, frame.width, frame.height)
            val x = mapping.imageX(event.x); val y = mapping.imageY(event.y)
            if (x in 0f..frame.width.toFloat() && y in 0f..frame.height.toFloat()) {
                taps.add(PointF(x, y)); overlay.calibration = taps.toList(); overlay.invalidate()
                if (taps.size == 4) {
                    saveCorners(taps.toList()); setCalibrating(false)
                    report("Keyboard aligned: A0–C8")
                } else report("Corner ${taps.size}/4 · next: ${listOf("top-right", "bottom-right", "bottom-left").getOrNull(taps.size - 1)}")
            }
            true
        }

        val toolbar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = android.view.Gravity.CENTER_VERTICAL
            background = shape(0xc0142535.toInt(), 0x8854819b.toInt(), 24)
            setPadding(dp(10), 0, dp(10), 0)
        }
        topBar = toolbar
        toolbar.addView(TextView(this).apply {
            text = if (compactToolbar) "PV" else "PIANO VISION"
            textSize = 15f
            letterSpacing = .09f
            setTextColor(ink)
            typeface = android.graphics.Typeface.DEFAULT_BOLD
            maxLines = 1
        }, LinearLayout.LayoutParams(0, -2, 1f))
        modeLabel = TextView(this).apply {
            text = if (compactToolbar) "— FPS" else "● LIVE  ·  — FPS"
            textSize = 11f
            setTextColor(mint)
            typeface = android.graphics.Typeface.DEFAULT_BOLD
            setPadding(dp(4), 0, dp(4), 0)
        }
        toolbar.addView(modeLabel)
        fun topAction(button: Button) {
            button.textSize = 11f
            button.minWidth = 0
            button.minimumWidth = 0
            button.setPadding(dp(6), 0, dp(6), 0)
            toolbar.addView(button, LinearLayout.LayoutParams(-2, dp(36)).apply { leftMargin = dp(5) })
        }
        topAction(action(if (compactToolbar) "Align" else "Calibrate", soft, ink) { showCalibrationMenu() })
        recordButton = action("● Record", 0xbb913f58.toInt(), Color.WHITE) {
            if (engine.recording) stopRecording() else startRecording()
        }
        refreshRecordButton()
        topAction(recordButton)
        timelineToggle = action("", soft, cyan) {
            timelineVisible = !timelineVisible
            getPreferences(MODE_PRIVATE).edit().putBoolean("timeline_visible", timelineVisible).apply()
            refreshFloatingPanels()
        }
        topAction(timelineToggle)
        controlsToggle = action("", soft, cyan) {
            controlsVisible = !controlsVisible
            getPreferences(MODE_PRIVATE).edit().putBoolean("controls_visible", controlsVisible).apply()
            refreshFloatingPanels()
        }
        topAction(controlsToggle)
        root.addView(toolbar, FrameLayout.LayoutParams(-1, dp(48), android.view.Gravity.TOP).apply {
            setMargins(dp(8), dp(8), dp(8), 0)
        })

        val controls = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(10), dp(12), dp(12))
        }
        fun label(text: String) {
            controls.addView(TextView(this).apply {
                this.text = text
                textSize = 10f
                letterSpacing = .15f
                typeface = android.graphics.Typeface.DEFAULT_BOLD
                setTextColor(muted)
                setPadding(dp(2), dp(7), 0, dp(6))
            })
        }
        fun buttons(vararg items: Button) {
            val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
            for ((index, button) in items.withIndex()) {
                row.addView(button, LinearLayout.LayoutParams(0, dp(40), 1f).apply {
                    if (index > 0) leftMargin = dp(6)
                })
            }
            controls.addView(row, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(6) })
        }
        fun full(button: Button) {
            controls.addView(button, LinearLayout.LayoutParams(-1, dp(40)).apply { bottomMargin = dp(6) })
        }

        status = TextView(this).apply {
            text = if (engine.ready) "Model ready · align the keyboard" else "Import a trained ONNX model to begin"
            textSize = 12f
            setTextColor(ink)
            background = shape(0x991a3140.toInt(), 0x99315669.toInt(), 12)
            setPadding(dp(12), dp(9), dp(12), dp(9))
            minHeight = dp(40)
        }
        controls.addView(status, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(4) })

        full(action("Restart camera", soft, ink) {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
                startCamera()
            else cameraPermission.launch(Manifest.permission.CAMERA)
        })
        label("KEYBOARD ALIGNMENT")
        buttons(action("Auto align", soft, ink) { autoAlignKeyboard() },
            action("Mark corners", soft, ink) { markCorners() })
        full(action("Toggle note labels", soft, ink) {
            overlay.showAll = !overlay.showAll; overlay.invalidate()
            status.text = if (overlay.showAll) "Showing all 88 labels" else "Showing octave markers and active notes"
        })
        full(action("Toggle hand skeleton", soft, ink) {
            showHandSkeleton = !showHandSkeleton
            if (!showHandSkeleton) { overlay.hands = emptyList(); overlay.invalidate() }
            status.text = if (showHandSkeleton) "Showing live fingertips and hand skeleton"
                          else "Hand drawing hidden"
        })

        label("CAPTURE")
        buttons(action("●  Record", 0xbb913f58.toInt(), Color.WHITE) { startRecording() },
            action("■  Stop", soft, ink) { stopRecording() })

        label("MODEL LIBRARY")
        modelBadge = TextView(this).apply {
            textSize = 12f; setTextColor(mint)
            setPadding(dp(4), dp(2), 0, dp(8))
        }
        controls.addView(modelBadge)
        refreshModelBadge()
        buttons(action("Models", soft, ink) { showModels() }, action("Settings", soft, ink) { showSettings() })

        label("MEASUREMENT")
        metricsBadge = TextView(this).apply {
            text = "Align a keyboard and import a model to measure"
            textSize = 12f; setTextColor(muted)
            setPadding(dp(4), dp(2), 0, dp(8))
        }
        controls.addView(metricsBadge)
        full(action("Export measurement report", soft, ink) { exportMetrics() })

        label("SCORE EXPORT")
        tempo = EditText(this).apply {
            hint = "BPM"; setText("120"); inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setSingleLine(true); textSize = 14f; setTextColor(ink); setHintTextColor(muted)
            background = shape(soft, 0xff31435d.toInt(), 10)
            setPadding(dp(10), 0, dp(8), 0)
        }
        meter = EditText(this).apply {
            hint = "Meter"; setText("4/4"); setSingleLine(true); textSize = 14f
            setTextColor(ink); setHintTextColor(muted)
            background = shape(soft, 0xff31435d.toInt(), 10)
            setPadding(dp(10), 0, dp(8), 0)
        }
        val fields = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        fields.addView(tempo, LinearLayout.LayoutParams(0, dp(40), 1f))
        fields.addView(meter, LinearLayout.LayoutParams(0, dp(40), 1f).apply { leftMargin = dp(6) })
        controls.addView(fields, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(6) })
        buttons(action("MusicXML", mint, 0xff102337.toInt()) {
            try {
                if (engine.recording) stopRecording()
                val bpm = tempo.text.toString().toInt()
                val parts = meter.text.toString().split('/').map { it.toInt() }
                require(parts.size == 2 && bpm in 30..300 && parts[0] in 1..12 && parts[1] in listOf(2, 4, 8))
                pendingXml = MusicXml.generate(engine.notes, bpm, parts[0], parts[1])
                xmlSaver.launch("piano-transcription.musicxml")
            } catch (e: Exception) { status.text = "Use BPM 30–300 and meter like 4/4: ${e.message}" }
        }, action("Raw JSON", soft, ink) {
            if (engine.recording) stopRecording()
            val raw = JSONArray()
            for (note in engine.notes) raw.put(JSONObject().put("midi", note.midi)
                .put("start", note.start).put("end", note.end)
                .put("hand", note.hand.name.lowercase()))
            pendingJson = raw.toString(2)
            jsonSaver.launch("piano-events.json")
        })

        val controlsCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = shape(panel, 0x8854819b.toInt(), 18)
            clipToOutline = true
        }
        controlsPanel = controlsCard
        val controlsTitle = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = android.view.Gravity.CENTER_VERTICAL
            setPadding(dp(12), dp(4), dp(6), 0)
        }
        controlsTitle.addView(TextView(this).apply {
            text = "⚙  CONTROLS"
            textSize = 12f; letterSpacing = .12f; setTextColor(ink)
            typeface = android.graphics.Typeface.DEFAULT_BOLD
        }, LinearLayout.LayoutParams(0, -2, 1f))
        controlsTitle.addView(action("×", 0x55182a40, ink) {
            controlsVisible = false
            getPreferences(MODE_PRIVATE).edit().putBoolean("controls_visible", false).apply()
            refreshFloatingPanels()
        }.apply { textSize = 20f }, LinearLayout.LayoutParams(dp(36), dp(36)))
        controlsCard.addView(controlsTitle)
        controlsCard.addView(android.widget.ScrollView(this).apply {
            isFillViewport = false
            addView(controls)
        }, LinearLayout.LayoutParams(-1, 0, 1f))
        val controlsWidth = minOf(dp(290), (resources.displayMetrics.widthPixels * .38f).toInt())
        root.addView(controlsCard, FrameLayout.LayoutParams(controlsWidth, -1,
            android.view.Gravity.TOP or android.view.Gravity.END).apply {
            setMargins(0, dp(64), dp(8), dp(8))
        })

        val timeline = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = shape(panel, 0xff2b3e57.toInt(), 14)
            setPadding(dp(12), dp(6), dp(12), dp(8))
        }
        timelinePanel = timeline
        val timelineTitle = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = android.view.Gravity.CENTER_VERTICAL
        }
        timelineTitle.addView(TextView(this).apply {
            text = "NOTE TIMELINE  ·  LAST 20 SECONDS"
            textSize = 10f; letterSpacing = .12f; setTextColor(ink)
            typeface = android.graphics.Typeface.DEFAULT_BOLD
        }, LinearLayout.LayoutParams(0, -2, 1f))
        timelineTitle.addView(action("×", 0x55182a40, ink) {
            timelineVisible = false
            getPreferences(MODE_PRIVATE).edit().putBoolean("timeline_visible", false).apply()
            refreshFloatingPanels()
        }.apply { textSize = 18f }, LinearLayout.LayoutParams(dp(28), dp(28)))
        timeline.addView(timelineTitle)
        roll = PianoRoll(this)
        timeline.addView(roll, LinearLayout.LayoutParams(-1, 0, 1f).apply { topMargin = dp(4) })
        val timelineWidth = minOf(dp(470), (resources.displayMetrics.widthPixels * .48f).toInt())
        val timelineHeight = minOf(dp(140),
            (resources.displayMetrics.heightPixels * .34f).toInt()).coerceAtLeast(dp(76))
        root.addView(timeline, FrameLayout.LayoutParams(timelineWidth, timelineHeight,
            android.view.Gravity.TOP or android.view.Gravity.START).apply {
            setMargins(dp(8), dp(64), 0, 0)
        })

        calibrationHint = TextView(this).apply {
            text = "Tap keyboard corners: LT → RT → RB → LB"
            textSize = 13f; setTextColor(ink)
            background = shape(0xcc142535.toInt(), 0xff54819b.toInt(), 18)
            setPadding(dp(16), dp(10), dp(16), dp(10))
        }
        root.addView(calibrationHint, FrameLayout.LayoutParams(-2, -2,
            android.view.Gravity.BOTTOM or android.view.Gravity.CENTER_HORIZONTAL).apply {
            bottomMargin = dp(12)
        })
        calibrationCancel = action("Cancel calibration", 0xcc182a40.toInt(), ink) {
            setCalibrating(false)
            report("Corner selection cancelled")
        }
        root.addView(calibrationCancel, FrameLayout.LayoutParams(-2, dp(40),
            android.view.Gravity.TOP or android.view.Gravity.END).apply {
            setMargins(0, dp(10), dp(10), 0)
        })
        refreshFloatingPanels()
        setContentView(root)
    }

    private fun refreshModelBadge() {
        refreshRecordButton()
        if (::modelBadge.isInitialized) {
            modelBadge.text = modelStore.active()?.let { "●  ${it.name}  ·  ${modelStore.list().size} saved" }
                ?: "○  No model selected  ·  ${modelStore.list().size} saved"
        }
    }

    private fun resetMeasurement(source: String) {
        performance.reset(source, modelStore.active()?.name ?: "No model", SystemClock.elapsedRealtimeNanos())
        cameraRate.reset()
        handRate.reset()
        rawHands = 0
        detectedHands = 0
        eligibleKeys = 0
        handLatencyMs = null
        lastMetricsUiNs = 0L
        updateMetricsBadge()
    }

    private fun updateMetricsBadge() {
        if (!::metricsBadge.isInitialized) return
        val result = performance.snapshot()
        val cameraFps = cameraRate.fps()
        modeLabel.text = cameraFps?.let {
            if (compactToolbar) "%.1f FPS".format(it) else "● LIVE  ·  %.1f FPS".format(it)
        } ?: if (compactToolbar) "— FPS" else "● LIVE  ·  — FPS"
        val input = cameraFps?.let { "%.1f camera FPS".format(it) } ?: "Camera FPS: —"
        val processed = result.processedFps?.let { "%.1f processed FPS".format(it) }
            ?: "Processed FPS: —"
        val tracking = handRate.fps()?.let { "%.1f hand FPS".format(it) } ?: "Hand FPS: —"
        metricsBadge.text = "$input  ·  $processed  ·  $tracking ($handBackend)  ·  ${engine.activeBackend}  ·  $frameSize"
    }

    private fun showMetrics() {
        val m = performance.snapshot()
        fun number(value: Double?, digits: Int = 1) = value?.let { "%.${digits}f".format(it) } ?: "—"
        val message = buildString {
            append("Source: ${m.source}\nModel: ${m.model}\n")
            append("Delivered camera frames: ${number(cameraRate.fps())} FPS (recent 2 s)\n")
            append("Analyzed frames: ${m.frames}\n")
            append("Wall-clock throughput: ${number(m.processedFps)} processed FPS\n")
            append("Hand tracking: ${number(handRate.fps())} FPS; detector=$handBackend, input=$handInputWidth px\n")
            append("Hands: $rawHands detected, $detectedHands shown, $eligibleKeys fingertip-near keys\n")
            append("Last hand inference: ${number(handLatencyMs)} ms\n")
            append("Backend: ${engine.activeBackend}; requested: ${engine.preferredBackend}\n")
            append("Analysis resolution: $frameSize\n")
            append("Inference (ONNX run): mean ${number(m.meanInferenceMs)} ms, p95 ${number(m.p95InferenceMs)} ms\n")
            append("Analysis (crop + model): mean ${number(m.meanAnalysisMs)} ms, p95 ${number(m.p95AnalysisMs)} ms\n")
            append("p95 uses the last 600 measured frames. Camera FPS measures frames delivered to analysis; processed FPS measures wall-clock throughput.\n")
        }
        AlertDialog.Builder(this).setTitle("Device measurements").setMessage(message)
            .setPositiveButton("Close", null).show()
    }

    private fun exportMetrics() {
        val m = performance.snapshot()
        if (m.frames == 0) { status.text = "Align a keyboard and analyze frames before exporting"; return }
        fun value(v: Double?): Any = v ?: JSONObject.NULL
        val report = JSONObject()
            .put("source", m.source).put("model", m.model)
            .put("processed_frames", m.frames).put("elapsed_seconds", m.elapsedSeconds)
            .put("processed_fps", value(m.processedFps))
            .put("inference_samples", m.inferenceSamples)
            .put("mean_inference_ms", value(m.meanInferenceMs))
            .put("p95_inference_ms_last_600", value(m.p95InferenceMs))
            .put("mean_analysis_ms", value(m.meanAnalysisMs))
            .put("p95_analysis_ms_last_600", value(m.p95AnalysisMs))
            .put("camera_delivered_fps", value(cameraRate.fps()))
            .put("hand_tracking_fps", value(handRate.fps()))
            .put("hand_detector_backend", handBackend)
            .put("hand_input_width", handInputWidth)
            .put("hand_detector_last_ms", value(handLatencyMs))
            .put("hands_detected", rawHands)
            .put("hands_displayed", detectedHands)
            .put("inference_backend", engine.activeBackend.name)
            .put("analysis_resolution", frameSize)
            .put("device", "${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}")
        pendingReport = report.toString(2)
        reportSaver.launch("piano-vision-metrics.json")
    }

    private fun importName(uri: Uri): String {
        val name = contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) cursor.getString(0) else null
        } ?: "Imported model"
        return name.removeSuffix(".onnx").take(60).ifBlank { "Imported model" }
    }
    private fun activate(saved: ModelStore.Saved) {
        try {
            synchronized(engine) {
                engine.stop()
                engine.loadModel(modelStore.bytes(saved.id))
                engine.loadSettings(modelStore.settings(saved.id))
            }
            modelStore.select(saved.id)
            status.text = "Active model: ${saved.name}"
            refreshModelBadge()
        } catch (e: Exception) { status.text = "Could not select model: ${e.message}" }
    }
    private fun showModels() {
        val models = modelStore.list()
        val active = modelStore.active()
        val options = models.map { if (it.id == active?.id) "✓ ${it.name}" else it.name } +
            listOf("＋ Import model", "Replace active model", "Rename active model", "Delete active model")
        AlertDialog.Builder(this).setTitle("Saved models (${models.size})")
            .setItems(options.toTypedArray()) { _, which ->
                if (which < models.size) { activate(models[which]); return@setItems }
                when (which - models.size) {
                    0 -> { replacingId = null; modelPicker.launch(arrayOf("*/*")) }
                    1 -> if (active != null) { replacingId = active.id; modelPicker.launch(arrayOf("*/*")) }
                         else status.text = "Import a model first"
                    2 -> if (active != null) {
                        val input = EditText(this).apply { setText(active.name); setSingleLine(true) }
                        AlertDialog.Builder(this).setTitle("Rename model").setView(input)
                            .setPositiveButton("Save") { _, _ ->
                                try { modelStore.rename(active.id, input.text.toString()); refreshModelBadge(); status.text = "Model renamed" }
                                catch (e: Exception) { status.text = e.message }
                            }.setNegativeButton("Cancel", null).show()
                    } else status.text = "Import a model first"
                    3 -> if (active != null) AlertDialog.Builder(this).setTitle("Delete ${active.name}?")
                        .setMessage("The saved ONNX weights and settings for this model will be removed from this phone.")
                        .setPositiveButton("Delete") { _, _ ->
                            synchronized(engine) { engine.unload() }
                            modelStore.delete(active.id)
                            modelStore.list().firstOrNull()?.let { activate(it) }
                            refreshModelBadge()
                            status.text = if (engine.ready) "Deleted ${active.name}; another model is active"
                                          else "Deleted ${active.name}; import a model to transcribe"
                        }.setNegativeButton("Cancel", null).show()
                    else status.text = "Import a model first"
                }
            }.setNegativeButton("Close", null).show()
    }
    private fun showSettings() {
        AlertDialog.Builder(this).setTitle("Settings")
            .setItems(arrayOf("Manage saved models", "Import active model thresholds (.json)",
                "View active model details", "Toggle strict fingertip gate",
                "ONNX inference backend", "Camera analysis resolution",
                "Hand detector input size")) { _, choice ->
                when (choice) {
                    0 -> showModels()
                    1 -> if (modelStore.active() != null) configPicker.launch(arrayOf("application/json", "*/*"))
                         else status.text = "Import a model first"
                    2 -> {
                        val selected = modelStore.active()
                        if (selected == null) status.text = "No active model"
                        else {
                            val config = JSONObject(String(modelStore.settings(selected.id)))
                            val details = "Name: ${selected.name}\nWindow: ${config.getInt("window")} frames\n" +
                                "Input: 1 × 3 × 80 × 624 → 88 keys\nPress: ${config.getDouble("threshold_on")}\n" +
                                "Release: ${config.getDouble("threshold_off")}\n" +
                                "Fingertip gate: ${if (engine.requiresHandHints) if (engine.strictHandGate) "strict" else "fallback allowed" else "visual-only model"}\n" +
                                "Saved models: ${modelStore.list().size}"
                            AlertDialog.Builder(this).setTitle("Active model").setMessage(details)
                                .setPositiveButton("OK", null).show()
                        }
                    }
                    3 -> {
                        val selected = modelStore.active()
                        if (selected == null) status.text = "Import a hand-guided model first"
                        else if (!engine.requiresHandHints) status.text = "The active model has no fingertip input"
                        else try {
                            val config = JSONObject(String(modelStore.settings(selected.id)))
                            val enabled = !config.optBoolean("require_visible_fingertip", true)
                            config.put("require_visible_fingertip", enabled)
                            val bytes = config.toString().toByteArray(Charsets.UTF_8)
                            synchronized(engine) { engine.loadSettings(bytes) }
                            modelStore.updateSettings(selected.id, bytes)
                            status.text = if (enabled) "Strict gate: notes need a visible fingertip near the key"
                                          else "Fallback enabled: vision may detect notes when hands are missed"
                        } catch (e: Exception) { status.text = "Could not change hand gate: ${e.message}" }
                    }
                    4 -> showBackendOptions()
                    5 -> showResolutionOptions()
                    6 -> showHandSizeOptions()
                }
            }.show()
    }
    private fun showBackendOptions() {
        val backends = PressEngine.Backend.values()
        AlertDialog.Builder(this).setTitle("Inference backend")
            .setSingleChoiceItems(backends.map { it.name }.toTypedArray(),
                backends.indexOf(engine.preferredBackend)) { dialog, index ->
                dialog.dismiss()
                val previous = engine.preferredBackend
                engine.preferredBackend = backends[index]
                try {
                    modelStore.active()?.let { selected -> synchronized(engine) {
                        engine.stop()
                        engine.loadModel(modelStore.bytes(selected.id))
                        engine.loadSettings(modelStore.settings(selected.id))
                    } }
                    getPreferences(MODE_PRIVATE).edit()
                        .putString("inference_backend", engine.preferredBackend.name).apply()
                    resetMeasurement("Live camera")
                    report("Active backend: ${engine.activeBackend}")
                } catch (e: Exception) {
                    engine.preferredBackend = previous
                    report("Could not switch backend: ${e.message}")
                }
            }.setNegativeButton("Cancel", null).show()
    }

    private fun showResolutionOptions() {
        val widths = intArrayOf(640, 960, 1280)
        val labels = arrayOf("640 × 360 · speed", "960 × 540 · balanced", "1280 × 720 · detail")
        val current = getPreferences(MODE_PRIVATE).getInt("analysis_width", 960)
        AlertDialog.Builder(this).setTitle("Camera analysis resolution")
            .setSingleChoiceItems(labels, widths.indexOf(current)) { dialog, index ->
                dialog.dismiss()
                if (current == widths[index]) return@setSingleChoiceItems
                getPreferences(MODE_PRIVATE).edit().putInt("analysis_width", widths[index]).apply()
                corners = emptyList()
                overlay.corners = emptyList()
                overlay.invalidate()
                handObservations.clear()
                resetMeasurement("Live camera")
                startCamera()
                report("Camera analysis requested: ${labels[index]}")
            }.setNegativeButton("Cancel", null).show()
    }
    private fun showHandSizeOptions() {
        val widths = intArrayOf(320, 480, 640)
        val labels = arrayOf("320 px · faster, less detail", "480 px · balanced", "640 px · more detail")
        AlertDialog.Builder(this).setTitle("Hand detector input width")
            .setSingleChoiceItems(labels, widths.indexOf(handInputWidth)) { dialog, index ->
                dialog.dismiss()
                handInputWidth = widths[index]
                getPreferences(MODE_PRIVATE).edit().putInt("hand_input_width", handInputWidth).apply()
                handObservations.clear()
                handRetryAfterNs = 0L
                handRate.reset()
                report("Hand detector input: ${labels[index]}")
            }.setNegativeButton("Cancel", null).show()
    }
    private fun saveCorners(points: List<PointF>) {
        val frame = latest ?: return
        corners = points.toList()
        handObservations.clear()
        resetHandDetector()
        val numbers = JSONArray()
        for (p in points) { numbers.put(p.x / frame.width); numbers.put(p.y / frame.height) }
        getPreferences(MODE_PRIVATE).edit().putString("corners", numbers.toString()).apply()
        overlay.corners = corners; overlay.invalidate()
        resetMeasurement("Live camera")
    }
    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            cameraRate.reset()
            handRate.reset()
            handObservations.clear()
            resetHandDetector()
            handRetryAfterNs = 0L
            val width = getPreferences(MODE_PRIVATE).getInt("analysis_width", 960)
            val analyzer = ImageAnalysis.Builder().setTargetResolution(Size(width, width * 9 / 16))
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
            analyzer.setAnalyzer(worker) { image ->
                val frameStart = SystemClock.elapsedRealtimeNanos()
                try {
                    cameraRate.record(image.imageInfo.timestamp)
                    val bitmap = imageToBitmap(image)
                    frameSize = "${bitmap.width}×${bitmap.height}"
                    val saved = getPreferences(MODE_PRIVATE).getString("corners", null)
                    if (corners.size != 4 && !calibrating && saved != null) {
                        val a = JSONArray(saved)
                        corners = (0..3).map { PointF(a.getDouble(2*it).toFloat() * bitmap.width,
                            a.getDouble(2*it+1).toFloat() * bitmap.height) }
                    }
                    val current = corners.toList()
                    val needsTracking = synchronized(engine) {
                        engine.requiresHandHints || engine.recording
                    }
                    val trackingEnabled = showHandSkeleton || needsTracking
                    if (trackingEnabled) requestHandDetection(bitmap, current, frameStart)
                    // Keep a brief last-good observation when MediaPipe misses a frame.
                    // The note gate expires before the visualization to limit stale-key presses.
                    val modelDetection = if (trackingEnabled) handObservations.recent(
                        frameStart, bitmap.width, bitmap.height,
                        500_000_000L, 350_000_000L) else null
                    val visibleDetection = if (showHandSkeleton) handObservations.recent(
                        frameStart, bitmap.width, bitmap.height,
                        800_000_000L, 650_000_000L) else null
                    detectedHands = visibleDetection?.hands?.size ?: 0
                    eligibleKeys = modelDetection?.hints?.take(88)?.count {
                        it >= FingertipGate.MIN_PROXIMITY } ?: 0
                    val handPoints = visibleDetection?.hands ?: emptyList()
                    var states = BooleanArray(88)
                    if (current.size == 4 && engine.ready) {
                        val warped = Keyboard.rectified(bitmap, current)
                        val timings = synchronized(engine) {
                            val detected = engine.analyze(Keyboard.modelFrame(warped),
                                fingertipHints = modelDetection?.hints ?: missingHandHints,
                                trackedHands = modelDetection?.hands ?: emptyList())
                            Pair(detected, engine.lastInferenceNanos)
                        }
                        states = timings.first
                        warped.recycle()
                        val completed = SystemClock.elapsedRealtimeNanos()
                        performance.record(completed, completed - frameStart, timings.second)
                    }
                    val now = SystemClock.elapsedRealtimeNanos()
                    if (now - lastMetricsUiNs > 1_000_000_000L) {
                        lastMetricsUiNs = now
                        runOnUiThread { updateMetricsBadge() }
                    }
                    if (now - lastPreviewUiNs >= 33_000_000L &&
                        previewUiPending.compareAndSet(false, true)) {
                        lastPreviewUiNs = now
                        val noteSnapshot = synchronized(engine) {
                            if (engine.recording) engine.timelineNotes() else null
                        }
                        runOnUiThread {
                            try {
                                if (isDestroyed) bitmap.recycle()
                                else {
                                    showPreviewFrame(bitmap, current, states, handPoints)
                                    if (noteSnapshot != null && synchronized(engine) { engine.recording }) {
                                        roll.notes = noteSnapshot; roll.invalidate()
                                    }
                                }
                            } finally { previewUiPending.set(false) }
                        }
                    } else bitmap.recycle()
                } catch (e: Exception) {
                    runOnUiThread { status.text = "Analysis: ${e.message}" }
                } finally { image.close() }
            }
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, analyzer)
        }, ContextCompat.getMainExecutor(this))
    }
    private fun resetHandDetector() {
        handWorker.execute {
            try { handDetector?.close() } finally { handDetector = null }
        }
    }

    // Limit the palm search to the keyboard and the space below it where wrists enter.
    // The crop stays fixed until calibration changes, preserving MediaPipe's video tracking.
    private fun handRegion(width: Int, height: Int, points: List<PointF>): Rect {
        if (points.size != 4) return Rect(0, 0, width, height)
        val left = points.minOf { it.x }
        val right = points.maxOf { it.x }
        val top = points.minOf { it.y }
        val bottom = points.maxOf { it.y }
        val keyWidth = right - left
        val keyHeight = bottom - top
        if (keyWidth < 1f || keyHeight < 1f) return Rect(0, 0, width, height)
        val xPad = maxOf(keyWidth * .25f, width * .08f)
        val yPad = maxOf(keyHeight, height * .08f)
        val x0 = (left - xPad).toInt().coerceIn(0, width - 1)
        val x1 = (right + xPad).toInt().coerceIn(x0 + 1, width)
        val y0 = (top - yPad).toInt().coerceIn(0, height - 1)
        val y1 = (bottom + maxOf(keyHeight * 3.5f, height * .2f)).toInt()
            .coerceIn(y0 + 1, height)
        return Rect(x0, y0, x1, y1)
    }
    private fun requestHandDetection(bitmap: Bitmap, current: List<PointF>, capturedNs: Long) {
        if (capturedNs < handRetryAfterNs ||
            capturedNs - lastHandRequestNs < 33_000_000L ||
            !handPending.compareAndSet(false, true)) return
        lastHandRequestNs = capturedNs
        val generation = handObservations.generation()
        // The hand worker owns this small copy; the analyzer may recycle the full frame immediately.
        val sourceWidth = bitmap.width
        val sourceHeight = bitmap.height
        val region = handRegion(sourceWidth, sourceHeight, current)
        val targetWidth = handInputWidth
        val scale = minOf(1f, targetWidth.toFloat() / region.width(),
            targetWidth.toFloat() / region.height())
        val small = try {
            val cropped = Bitmap.createBitmap(bitmap, region.left, region.top,
                region.width(), region.height())
            if (scale == 1f) cropped.copy(Bitmap.Config.ARGB_8888, false).also {
                if (cropped !== bitmap) cropped.recycle()
            } else Bitmap.createScaledBitmap(cropped,
                (region.width() * scale).toInt().coerceAtLeast(1),
                (region.height() * scale).toInt().coerceAtLeast(1), true).also {
                if (cropped !== bitmap) cropped.recycle()
            }
        } catch (e: Exception) {
            handPending.set(false)
            return
        }
        val sx = small.width / region.width().toFloat()
        val sy = small.height / region.height().toFloat()
        val scaledCorners = current.map { PointF((it.x - region.left) * sx,
            (it.y - region.top) * sy) }
        try {
            handWorker.execute {
                try {
                    val detector = handDetector ?: HandHints(this).also {
                        handDetector = it
                        handBackend = it.backend
                    }
                    val started = SystemClock.elapsedRealtimeNanos()
                    val result = detector.detect(small, scaledCorners)
                    val completed = SystemClock.elapsedRealtimeNanos()
                    handLatencyMs = (completed - started) / 1_000_000.0
                    rawHands = result.hands.size
                    val restored = result.hands.map { hand ->
                        hand.copy(points = hand.points.map {
                            PointF(it.x / sx + region.left, it.y / sy + region.top)
                        })
                    }
                    handObservations.observe(if (restored.isEmpty()) null else result.copy(hands = restored),
                        capturedNs, completed, sourceWidth, sourceHeight, generation)
                    handRate.record(completed)
                } catch (e: Exception) {
                    rawHands = 0
                    handBackend = "Detector unavailable"
                    handRetryAfterNs = SystemClock.elapsedRealtimeNanos() + 2_000_000_000L
                } finally {
                    small.recycle()
                    handPending.set(false)
                }
            }
        } catch (e: java.util.concurrent.RejectedExecutionException) {
            small.recycle()
            handPending.set(false)
        }
    }
    private fun showPreviewFrame(frame: Bitmap, points: List<PointF>, states: BooleanArray,
                                 handPoints: List<HandHints.TrackedHand>) {
        val previous = latest
        preview.setImageBitmap(frame)
        latest = frame
        if (previous !== frame) previous?.recycle()
        overlay.frameWidth = frame.width; overlay.frameHeight = frame.height
        overlay.corners = points; overlay.pressed = states
        overlay.hands = if (showHandSkeleton) handPoints else emptyList()
        overlay.invalidate()
    }
    private fun imageToBitmap(image: androidx.camera.core.ImageProxy): Bitmap {
        val raw = image.toBitmap()
        val rotation = image.imageInfo.rotationDegrees
        if (rotation == 0) return raw
        val result = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height,
            Matrix().apply { postRotate(rotation.toFloat()) }, true)
        raw.recycle()
        return result
    }
    override fun onDestroy() {
        synchronized(engine) { engine.close() }
        handWorker.execute { handDetector?.close(); handDetector = null }
        handWorker.shutdown()
        worker.shutdown()
        super.onDestroy()
    }
}

class PianoRoll(context: android.content.Context) : View(context) {
    var notes: List<PressEngine.Note> = emptyList()
    private val pen = Paint(Paint.ANTI_ALIAS_FLAG)
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val last = notes.maxOfOrNull { it.end } ?: 0.0
        val start = maxOf(0.0, last - 20.0)
        val density = resources.displayMetrics.density
        val labelWidth = 58f * density
        val plotWidth = (width - labelWidth).coerceAtLeast(1f)
        val laneHeight = height / 3f
        val lanes = listOf(
            Triple(HandSide.LEFT, "LEFT", 0xff66dbff.toInt()),
            Triple(HandSide.RIGHT, "RIGHT", 0xfffa90c6.toInt()),
            Triple(HandSide.UNKNOWN, "UNKNOWN", 0xffadb8c9.toInt()))
        for ((lane, description) in lanes.withIndex()) {
            val top = lane * laneHeight
            pen.color = if (lane % 2 == 0) 0x4412243a else 0x44102034
            canvas.drawRect(0f, top, width.toFloat(), top + laneHeight, pen)
            pen.color = description.third; pen.textSize = 11f * density
            canvas.drawText(description.second, 7f * density, top + laneHeight / 2 + 4f * density, pen)
            pen.color = 0x882e4661.toInt(); pen.strokeWidth = 1f
            canvas.drawLine(0f, top, width.toFloat(), top, pen)
        }
        for (second in 0..20 step 2) {
            val x = labelWidth + second / 20f * plotWidth
            pen.color = 0x7721344a; pen.strokeWidth = 1f
            canvas.drawLine(x, 0f, x, height.toFloat(), pen)
        }
        if (notes.isEmpty()) {
            pen.color = 0xff91a9c3.toInt(); pen.textSize = 13f
            canvas.drawText("Play to see live notes by hand", labelWidth + 8f, height / 2f, pen)
        }
        for (n in notes) {
            if (n.end < start) continue
            val lane = lanes.indexOfFirst { it.first == n.hand }.coerceAtLeast(0)
            val x0 = (labelWidth + (n.start - start) / 20.0 * plotWidth).toFloat()
                .coerceIn(labelWidth, width.toFloat())
            val x1 = (labelWidth + (n.end - start) / 20.0 * plotWidth).toFloat()
                .coerceIn(labelWidth, width.toFloat())
            val y = lane * laneHeight + 5f * density +
                (1f - (n.midi - 21) / 87f) * (laneHeight - 10f * density)
            pen.color = lanes[lane].third
            canvas.drawRoundRect(x0, y - 2f * density,
                (x1.coerceAtLeast(x0 + 3f * density)).coerceAtMost(width.toFloat()),
                y + 2f * density, 2f * density, 2f * density, pen)
        }
    }
}
