package dev.azaeldrm.roar

/**
 * A model's download as Settings shows it ([ModelState]): [status] absent, paused, waiting, downloading, ready or
 * failed, why it failed, and [bytes] on the phone of [size]. Pure, so the rules are unit-tested.
 */
internal data class Shown(
  val status: String,
  val problem: String?,
  val bytes: Long,
  val size: Long,
) {
  val percent get() = when (status) {
    "ready" -> 100
    else -> if (size <= 0) 0 else (bytes.coerceIn(0, size) * 100 / size).toInt().coerceAtMost(99)
  }
}
