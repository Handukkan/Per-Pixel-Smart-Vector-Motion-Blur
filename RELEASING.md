# Releasing

## One-time setup: a stable signing key

Android only installs an update over an app signed with the **same key**. Builds signed with the throwaway debug key (what you get without the secrets below) cannot update each other across machines, and users have to uninstall first.

1. Create a keystore once and keep it somewhere safe. **If you lose it you cannot ship updates to people who installed a build signed with it. Never commit it** (`*.jks` is in `.gitignore`).

   ```bash
   keytool -genkeypair -v -keystore ovb-release.jks -alias ovb \
       -keyalg RSA -keysize 4096 -validity 10000
   ```

2. Encode it: `base64 -w0 ovb-release.jks` (macOS: `base64 -i ovb-release.jks`).
3. In the repository: *Settings -> Secrets and variables -> Actions -> New repository secret*, and add:

   | Secret | Value |
   |--------|-------|
   | `OVB_KEYSTORE_BASE64` | the base64 text from step 2 |
   | `OVB_KEYSTORE_PASSWORD` | the keystore password |
   | `OVB_KEY_ALIAS` | `ovb` (the alias from step 1) |
   | `OVB_KEY_PASSWORD` | the key password |

The workflow decodes the keystore on the runner and Gradle reads it through `OVB_KEYSTORE_FILE` (see `app/build.gradle.kts`). To sign a local build, export the same four `OVB_*` variables (with `OVB_KEYSTORE_FILE` pointing at the file) before `gradle assembleRelease`.

## Each release

1. Bump `versionCode` and `versionName` in `app/build.gradle.kts`.
2. Add a section to `CHANGELOG.md`.
3. Merge to `main`, then tag and push:

   ```bash
   git tag v1.4
   git push origin v1.4
   ```

4. The **Build OpenVectorBlur APK** workflow builds the release APK and attaches `OpenVectorBlur-v1.5-release.apk` to a GitHub Release (with generated notes). Edit the notes if you like.
5. Check the build before announcing it:
   - the workflow log has no "No OVB_KEYSTORE_BASE64 secret" warning;
   - `apksigner verify --print-certs OpenVectorBlur-v1.5-release.apk` shows your key (apksigner is in the Android SDK `build-tools`);
   - install it on a phone and export a short video. The export log should print `Flow grid:` and `Stage overlap ... on`.

You can also run the workflow by hand from the *Actions* tab and choose `release` or `debug`; that only uploads an artifact and does not publish anything.

## Notes

- R8 / minification is off on purpose: `NativeFlow`'s JNI functions are found by name. If you ever turn it on, keep that class and its `external` methods.
- `lintVital` is off for release builds so unreviewed lint checks cannot block the APK. Run `gradle lint` by hand if you want the report.
- Only `arm64-v8a` is built.
