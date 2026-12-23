val roarVersionProp = (project.findProperty("roarVersion")?.toString() ?: "").trim()
val roarVersion: String =
    roarVersionProp.ifEmpty {
        val pubspec = file("../pubspec.yaml")
        val match = Regex("""^version:\s*([0-9]+\.[0-9]+\.[0-9]+(?:[+-][^\s#]+)?)""", RegexOption.MULTILINE)
            .find(pubspec.readText(Charsets.UTF_8))
        match?.groupValues?.get(1)
            ?: throw GradleException("roar_flutter: could not read version from ${pubspec.path}")
    }

val roarMavenRepo: String? =
    (project.findProperty("roarMavenRepo")?.toString()
        ?: System.getenv("ROAR_MAVEN_REPO"))
        ?.trim()
        ?.takeIf { it.isNotEmpty() }

group = "dev.azaeldrm.roar.flutter"
version = roarVersion

buildscript {
    val kotlinVersion = "2.4.20"
    repositories {
        google()
        mavenCentral()
    }

    dependencies {
        classpath("com.android.tools.build:gradle:9.3.1")
        classpath("org.jetbrains.kotlin:kotlin-gradle-plugin:$kotlinVersion")
    }
}

allprojects {
    repositories {
        if (roarMavenRepo != null) {
            maven { url = uri(roarMavenRepo) }
        }
        google()
        mavenCentral()
    }
}

plugins {
    id("com.android.library")
}

android {
    namespace = "dev.azaeldrm.roar.flutter"

    compileSdk = 36
    buildToolsVersion = "36.0.0"
    ndkVersion = "27.1.12297006"

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    sourceSets {
        getByName("main") {
            java.srcDirs("src/main/kotlin")
        }
    }

    defaultConfig {
        // Matches android-core: requires API 31+ (Build.SOC_MODEL / Files.move).
        minSdk = 31
        // Matches android-core: arm64-v8a (phones) and x86_64 (emulators).
        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

dependencies {
    implementation("dev.azaeldrm.roar:roar-android:$roarVersion")
}

tasks.register<JavaExec>("runKotlinUnitTests") {
    group = "verification"
    description = "Runs pure-JVM Kotlin unit tests for once-only replies, permissions, and custom model parsing."
    val mainCompile = tasks.named<org.jetbrains.kotlin.gradle.tasks.KotlinCompile>("compileDebugKotlin")
    val testCompile = tasks.named<org.jetbrains.kotlin.gradle.tasks.KotlinCompile>("compileDebugUnitTestKotlin")
    dependsOn(mainCompile, testCompile)
    mainClass.set("dev.azaeldrm.roar.flutter.RoarFlutterPluginLogicTestKt")
    classpath = files(
        mainCompile.flatMap { it.destinationDirectory },
        testCompile.flatMap { it.destinationDirectory },
        testCompile.map { it.libraries },
    )
}
