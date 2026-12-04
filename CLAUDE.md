# CLAUDE.md

Guidance for Claude Code when working in this repository. The README is the full reference
for what the app does and which emotion models it offers. `RoEmotion/docs/cardboard-ar.md`
describes AR Mode, and `RoEmotion/scripts/README.md` describes how the models were exported.
This file covers what you need to build, test and change the code safely.

## What this is

RoEmotion is an Android app (Kotlin, Camera2, View Binding) that recognizes emotions from LED
wristbands filmed with a rolling-shutter phone camera. A YOLO model finds each wristband's
light trace and one of thirteen bundled models classifies the emotion on the phone. The
Android project is in the inner `RoEmotion/` folder, and `app` is its only module. `Arduino/`
holds one wristband sketch for each of three users. `RoEmotion/scripts/` holds the Python and
C++ tools that export and verify the emotion models.

- Application ID and namespace: `com.developer27.xemotion`
- SDK levels: min 26, target 36, compile 36; NDK 28.2.13676358
- Build: Gradle 9.3.1 (wrapper), Android Gradle Plugin 9.1.0, Java 17 bytecode
- Version: `versionName` 1.0, `versionCode` 2
- Runtimes: OpenCV 5.0.0.1, PyTorch Android 1.13.1, LiteRT 2.2.0

## Commands

Run these from the inner `RoEmotion/` folder:

```bash
bash gradlew :app:testDebugUnitTest :app:lintDebug :app:assembleDebug :app:assembleDebugAndroidTest
bash gradlew assembleRelease
bash gradlew :app:connectedDebugAndroidTest \
  -Pandroid.testInstrumentationRunnerArguments.class=com.developer27.xemotion.ar.CardboardInstrumentedTest
```

- `gradlew` is committed without the executable bit, so start it with `bash`. The README
  writes `./gradlew`, which needs that bit.
- The last command needs a connected phone and runs one instrumented test class.
- `gradle/gradle-daemon-jvm.properties` asks for a JetBrains JDK 21 to run Gradle.
- Run one unit test class with
  `bash gradlew :app:testDebugUnitTest --tests "com.developer27.xemotion.inference.EmotionModelCatalogTest"`.
- The sketches in `Arduino/` have no command-line build. Open the `.ino` file in the Arduino
  IDE. A comment in each sketch names the board, a XIAO ESP32C3.
- The model tools are run from `RoEmotion/`, starting with
  `python3 scripts/convert_emotion_models.py --source-dir <folder>`. Follow `scripts/README.md`.

## Where things are

Under `RoEmotion/app/src/main/java/com/developer27/xemotion/`:

- `ar/`: AR Mode, the side-by-side view for a Cardboard viewer.
- `camera/` and `storage/`: the camera session, exposure and zoom; saving through `MediaStore`.
- `inference/`: loading and running the models, the model catalog and its picker.
  `inference/local/` runs the models on images and datasets chosen from storage.
- `videoprocessing/`: settings, contour and YOLO detection, traces and drawing.

Elsewhere in `RoEmotion/`: `app/src/main/assets/` (the YOLO model, the thirteen emotion models
and their manifest), `app/src/test/` and `app/src/androidTest/` (unit and on-device tests),
and `docs/releases/2026-09-16.md` (the release notes for version 1.0).

## Things to know before changing code

- **Models are in Git LFS.** `.gitattributes` sends `*.pt`, `*.tflite`, `*.aar` and `*.apk` to
  LFS. Each emotion model is 95 to 115 MB. Without Git LFS a checkout holds pointer files.
- **The NDK version is fixed.** The build copies `libc++_shared.so` out of NDK 28.2.13676358
  (`prepareModernCxxRuntime` in `app/build.gradle.kts`), so that NDK must be installed.
- **Model IDs are saved on phones.** `EmotionModelCatalog.kt` builds each asset name as
  `current_<split>_<architecture>_<trace>.pt` and stores the chosen ID in preferences. Do not
  rename IDs or assets. The current models share nine labels in a fixed order.
- **Generated model files.** `scripts/convert_emotion_models.py` writes the `current_*.pt`
  assets, `emotion_models_manifest.json` and the test fixture
  `emotion_model_smoke_predictions.json`. Do not edit them by hand.
- **Do not stage local files.** `scripts/README.md` puts downloaded weights and reports in
  `RoEmotion/output/`, which no `.gitignore` rule covers. Android Studio rewrites tracked
  files in `.idea/` and `RoEmotion/.idea/`.
- **Unused folders.** `RoEmotion/OpenCV-4.10.0/` and the two `.aar` files in `app/libs/` are
  tracked but not built: `settings.gradle.kts` includes only `:app`, no dependency names them,
  and OpenCV comes from Maven. Do not edit them.
- **The app is offline.** The manifest has no internet permission. Do not add network calls.
- **Release signing.** The release build type uses the debug signing configuration on purpose,
  so a new APK can update an installed one. Do not change it without being asked.
- **The version is in several places:** `versionName` and `versionCode` in
  `app/build.gradle.kts`, `about_version` and `about_release_date` in
  `app/src/main/res/values/about_strings.xml`, and the README. The README still describes the
  September 16th release, while the About screen says October 29th 2026.
- **Wristband sketches.** Each one hard-codes its user's 5-bit code, pins D2 and D4 and a
  166 microsecond step. The header comment of the User 1 sketch says 10101, but its loop
  writes 0, 1, 0, 1, 0. Ask before changing either.

## Writing style

Most commit subjects carry the author's initials and the date, then a sentence in the past
tense that ends with a period, for example
"<DKA - October 29th 2026> Released RoEmotion app for MobiCom Demo.". When behavior changes,
update the README and the matching file in `docs/` in the same piece of work.
