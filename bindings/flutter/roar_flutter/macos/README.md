# Bundling libroar.dylib on macOS

`roar_flutter` does not ship a prebuilt macOS `libroar.dylib`. To bundle a
user-supplied `libroar.dylib` into a Flutter macOS app:

1. Build `libroar.dylib` from Roar's Rust workspace (`cargo build --manifest-path engine/Cargo.toml --release -p roar-abi`, producing `engine/target/release/libroar.dylib`).
2. Set its install name to `@rpath/libroar.dylib`:
   ```sh
   install_name_tool -id @rpath/libroar.dylib libroar.dylib
   ```
3. In your Flutter app's Xcode workspace (`macos/Runner.xcworkspace`), add
   `libroar.dylib` to the `Runner` target under **Frameworks, Libraries, and
   Embedded Content** with **Embed & Sign**.
4. Ensure `LD_RUNPATH_SEARCH_PATHS` includes `@executable_path/../Frameworks`
   (the Flutter macOS runner template already sets this).

At runtime, `RoarFlutter.openLibrary()` (or `RoarLibrary.open()`) loads
`libroar.dylib` from the app bundle's `Frameworks/` directory automatically.
During local development you can also point `ROAR_LIB_DIR` at the folder
containing `libroar.dylib`.
