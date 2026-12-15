plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
extra["ASSET_DIR"] = "$projectDir/src/main/assets"
apply(from = "download_tasks.gradle.kts")
android {
    namespace = "com.nightsproject.pianovision"
    compileSdk = 35
    defaultConfig {
        applicationId = "com.nightsproject.pianovision"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    androidResources { noCompress += listOf("task") }
    buildTypes {
        getByName("release") {
            // Installable performance test build. Production distribution needs its own signing key.
            signingConfig = signingConfigs.getByName("debug")
            isMinifyEnabled = false
        }
    }
}
dependencies {
    implementation("com.google.mediapipe:tasks-vision:0.10.32")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("androidx.camera:camera-core:1.5.1")
    implementation("androidx.camera:camera-camera2:1.5.1")
    implementation("androidx.camera:camera-lifecycle:1.5.1")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    testImplementation("junit:junit:4.13.2")
}
