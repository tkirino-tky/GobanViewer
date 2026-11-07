package com.github.tkirino.gobanviewer.network

import android.util.Log
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class HttpServerManager(
    private val port: Int = 8080,
    private val onGetPreview: () -> ByteArray?,
    private val onGetSnapshot: () -> ByteArray?,
    private val onCommandReceived: (String) -> Unit
) {
    private var serverSocket: ServerSocket? = null
    private var isRunning = false
    private val executor: ExecutorService = Executors.newCachedThreadPool()

    fun start() {
        if (isRunning) return
        isRunning = true
        executor.execute {
            try {
                serverSocket = ServerSocket(port)
                Log.d("HttpServer", "HTTPサーバーがポート $port で起動しました。")

                while (isRunning) {
                    val socket = serverSocket?.accept() ?: break
                    executor.execute { handleClient(socket) }
                }
            } catch (e: Exception) {
                Log.e("HttpServer", "サーバーエラー: ${e.message}")
            }
        }
    }

    private fun handleClient(socket: Socket) {
        try {
            val reader = BufferedReader(InputStreamReader(socket.getInputStream()))
            val requestLine = reader.readLine() ?: return
            val tokens = requestLine.split(" ")
            if (tokens.size < 2) {
                socket.close()
                return
            }

            val method = tokens[0]
            val path = tokens[1]

            // ヘッダーの読み飛ばし
            var line: String
            var contentLength = 0
            while (reader.readLine().also { line = it } != null && line.isNotEmpty()) {
                if (line.startsWith("Content-Length:", ignoreCase = true)) {
                    contentLength = line.substring(15).trim().toIntOrNull() ?: 0
                }
            }

            val outputStream = socket.getOutputStream()

            when {
                // 1. プレビュー用JPEG画像のリクエスト（/preview または互換用の /photo.jpg）
                method == "GET" && (path == "/preview" || path == "/photo.jpg") -> {
                    val jpegData = onGetPreview()
                    if (jpegData != null) {
                        val header = "HTTP/1.1 200 OK\r\n" +
                                "Content-Type: image/jpeg\r\n" +
                                "Content-Length: ${jpegData.size}\r\n\r\n"
                        outputStream.write(header.toByteArray())
                        outputStream.write(jpegData)
                    } else {
                        sendResponse(outputStream, 404, "Not Found")
                    }
                }

                // 2. 高解像度PNG画像（スナップショット）のリクエスト
                method == "GET" && path == "/snapshot" -> {
                    val pngData = onGetSnapshot()
                    if (pngData != null) {
                        val header = "HTTP/1.1 200 OK\r\n" +
                                "Content-Type: image/png\r\n" +
                                "Content-Length: ${pngData.size}\r\n\r\n"
                        outputStream.write(header.toByteArray())
                        outputStream.write(pngData)
                    } else {
                        sendResponse(outputStream, 404, "Not Found")
                    }
                }

                // 3. 制御コマンド（START / ABORT など）の受信
                method == "POST" && path == "/command" -> {
                    val bodyChars = CharArray(contentLength)
                    reader.read(bodyChars)
                    val body = String(bodyChars)

                    // コマンド処理を通知
                    onCommandReceived(body)

                    sendResponse(outputStream, 200, "OK")
                }

                else -> {
                    sendResponse(outputStream, 404, "Not Found")
                }
            }

            outputStream.flush()
        } catch (e: Exception) {
            Log.e("HttpServer", "クライアント処理エラー: ${e.message}")
        } finally {
            try {
                socket.close()
            } catch (_: Exception) {}
        }
    }

    private fun sendResponse(outputStream: java.io.OutputStream, statusCode: Int, responseString: String) {
        val statusLine = when (statusCode) {
            200 -> "HTTP/1.1 200 OK"
            404 -> "HTTP/1.1 404 Not Found"
            else -> "HTTP/1.1 500 Internal Server Error"
        }
        val bytes = responseString.toByteArray()
        val header = "$statusLine\r\n" +
                "Content-Type: text/plain; charset=UTF-8\r\n" +
                "Content-Length: ${bytes.size}\r\n\r\n"
        outputStream.write(header.toByteArray())
        outputStream.write(bytes)
    }

    fun stop() {
        isRunning = false
        try {
            serverSocket?.close()
        } catch (_: Exception) {}
        executor.shutdown()
    }
}
