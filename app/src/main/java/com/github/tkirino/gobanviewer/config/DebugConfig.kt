package com.github.tkirino.gobanviewer.config

object DebugConfig {
    // 1) YOLO判定結果・元画像の保存デバッグフラグ（必要に応じてON/OFF切り替え可能）
    var DEBUG_SAVE_YOLO: Boolean = false

    // 2) 1000x1000 矩形化画像（PNG）の保存・確認用デバッグフラグ
    var DEBUG_SAVE_RECTIFIED: Boolean = false

    // 3) 361区画分割画像の保存・確認用デバッグフラグ（次のステップで使用）
    var DEBUG_SAVE_GRID_PATCHES: Boolean = false

    // 4) 不合格（コーナー未検出・一次試験干渉疑い）画像の保存デバッグフラグ（Downloadフォルダへ保存）
    var DEBUG_SAVE_REJECTED: Boolean = false

    // 5) 盤面外周・遮蔽（interference）検知画像の保存デバッグフラグ
    var DEBUG_SAVE_INTERFERENCE: Boolean = true

    // 6) 下端木部帯の時空図画像（bottom_spacetime.png）の保存デバッグフラグ
    var DEBUG_SAVE_BOTTOM_SPACETIME: Boolean = false

    // 7) 干渉CNNでブロックされた矩形化画像の保存デバッグフラグ（Download/GobanViewer_Blocked）
    var DEBUG_SAVE_BLOCKED: Boolean = true

    // 8) 送信候補（合格）矩形化PNGの保存デバッグフラグ（Download/GobanViewer_Sent）
    var DEBUG_SAVE_SENT: Boolean = false

    // 9) 外周干渉プローブのCSVログ出力フラグ（Download/GobanViewer_Interference/.../interference_log.csv）
    var DEBUG_SAVE_INTERFERENCE_LOG: Boolean = false
}
