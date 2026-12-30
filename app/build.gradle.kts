plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// Release signing comes from the environment (see RELEASING.md). Without a keystore the release
// APK is signed with the debug key, so it still installs, but updates then need the same machine.
val releaseKeystore: String? = System.getenv("OVB_KEYSTORE_FILE")?.takeIf { file(it).exists() }

android {
    namespace = "com.hikkiv.openvectorblur"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.hikkiv.openvectorblur"
        minSdk = 26
        targetSdk = 34
        versionCode = 4
        versionName = "1.4"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-O3", "-std=c++17", "-ffast-math")
                arguments += listOf("-DANDROID_STL=c++_shared")
            }
        }
    }

    signingConfigs {
        if (releaseKeystore != null) {
            create("release") {
                storeFile = file(releaseKeystore)
                storePassword = System.getenv("OVB_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("OVB_KEY_ALIAS")
                keyPassword = System.getenv("OVB_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            // R8 stays off on purpose: NativeFlow's JNI functions are looked up by name, and the
            // APK is small anyway (the native libraries dominate it).
            isMinifyEnabled = false
            isShrinkResources = false
            signingConfig = signingConfigs.getByName(if (releaseKeystore != null) "release" else "debug")
        }
    }

    lint {
        // lintVital would otherwise gate assembleRelease on checks nobody has tuned for this app.
        checkReleaseBuilds = false
    }

    buildFeatures {
        prefab = true
        viewBinding = true
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.4")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    implementation("org.opencv:opencv:4.10.0")
}
