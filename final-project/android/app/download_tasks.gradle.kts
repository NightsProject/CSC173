import java.net.URI
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

val model = file("${extra["ASSET_DIR"]}/hand_landmarker.task")
val expected = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"

fun File.digest(): String {
    val sha = MessageDigest.getInstance("SHA-256")
    inputStream().use { stream ->
        val bytes = ByteArray(8192)
        while (true) {
            val count = stream.read(bytes)
            if (count < 0) break
            sha.update(bytes, 0, count)
        }
    }
    return sha.digest().joinToString("") { "%02x".format(it) }
}

val downloadHandTask = tasks.register("downloadHandTask") {
    outputs.file(model)
    doLast {
        if (model.exists() && model.digest() == expected) return@doLast
        model.parentFile.mkdirs()
        val temporary = file("${model.absolutePath}.part")
        try {
            URI("https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task")
                .toURL().openStream().use { input ->
                    Files.copy(input, temporary.toPath(), StandardCopyOption.REPLACE_EXISTING)
                }
            check(temporary.digest() == expected) { "Hand task checksum mismatch" }
            Files.move(temporary.toPath(), model.toPath(), StandardCopyOption.REPLACE_EXISTING)
        } finally {
            temporary.delete()
        }
    }
}
tasks.named("preBuild") { dependsOn(downloadHandTask) }
