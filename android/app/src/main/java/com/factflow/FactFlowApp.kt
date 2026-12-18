package com.factflow

import android.app.Application
import android.content.Context
import android.os.Build
import com.factflow.network.FactFlowApi
import com.jakewharton.retrofit2.converter.kotlinx.serialization.asConverterFactory
import kotlinx.serialization.json.Json
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.logging.HttpLoggingInterceptor
import retrofit2.Retrofit
import java.util.concurrent.TimeUnit

class FactFlowApp : Application() {

    companion object {
        lateinit var instance: FactFlowApp
            private set

        lateinit var api: FactFlowApi
            private set

        private const val PREFS_NAME = "factflow_settings"
        private const val KEY_BASE_URL = "backend_base_url"
        private const val KEY_USE_SEARCH = "use_google_search"
        private const val KEY_CUSTOM_API_KEY = "custom_gemini_api_key"
        private const val KEY_SELECTED_MODEL = "selected_gemini_model"

        val isEmulator: Boolean by lazy {
            Build.FINGERPRINT.startsWith("generic") ||
            Build.MODEL.contains("google_sdk") ||
            Build.MODEL.contains("Emulator") ||
            Build.MODEL.contains("Android SDK built for x86") ||
            Build.HARDWARE.contains("goldfish") ||
            Build.HARDWARE.contains("ranchu") ||
            Build.PRODUCT.contains("sdk") ||
            Build.PRODUCT.contains("vbox")
        }

        fun defaultBaseUrl(): String {
            return if (isEmulator) "http://10.0.2.2:8000" else "http://127.0.0.1:8000"
        }

        fun sanitizeUrl(raw: String?): String? {
            if (raw.isNullOrBlank()) return null
            var s = raw.trim()
            if (!s.startsWith("http://") && !s.startsWith("https://")) {
                s = "http://$s"
            }
            if (!s.endsWith("/")) {
                s = "$s/"
            }
            val parsed = s.toHttpUrlOrNull() ?: return null
            return if (parsed.host.isBlank()) null else s
        }

        fun getBaseUrl(): String {
            val prefs = instance.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            val saved = prefs.getString(KEY_BASE_URL, null)
            return sanitizeUrl(saved) ?: defaultBaseUrl()
        }

        fun setBaseUrl(newUrl: String): Boolean {
            val valid = sanitizeUrl(newUrl) ?: return false
            instance.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_BASE_URL, valid)
                .apply()

            instance.buildRetrofitApi(valid)
            return true
        }

        fun isSearchEnabled(): Boolean {
            val prefs = instance.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            return prefs.getBoolean(KEY_USE_SEARCH, false)
        }

        fun setSearchEnabled(enabled: Boolean) {
            instance.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_USE_SEARCH, enabled)
                .apply()
        }

        fun getApiKey(): String {
            val prefs = instance.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            return prefs.getString(KEY_CUSTOM_API_KEY, "") ?: ""
        }

        fun setApiKey(key: String) {
            instance.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_CUSTOM_API_KEY, key.trim())
                .apply()
        }

        fun getSelectedModel(): String {
            val prefs = instance.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            return prefs.getString(KEY_SELECTED_MODEL, "gemini-flash-lite-latest") ?: "gemini-flash-lite-latest"
        }

        fun setSelectedModel(model: String) {
            instance.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_SELECTED_MODEL, model.trim())
                .apply()
        }
    }

    override fun onCreate() {
        super.onCreate()
        instance = this
        buildRetrofitApi(getBaseUrl())
    }

    private fun buildRetrofitApi(baseUrl: String) {
        val contentType = "application/json".toMediaType()
        val json = Json { ignoreUnknownKeys = true }

        val logging = HttpLoggingInterceptor().apply {
            level = HttpLoggingInterceptor.Level.BODY
        }

        val headersInterceptor = okhttp3.Interceptor { chain ->
            val builder = chain.request().newBuilder()
                .header("X-Use-Search", if (isSearchEnabled()) "true" else "false")
                .header("X-Gemini-Model", getSelectedModel())

            val apiKey = getApiKey()
            if (apiKey.isNotBlank()) {
                builder.header("X-Gemini-Api-Key", apiKey)
            }

            chain.proceed(builder.build())
        }

        val client = OkHttpClient.Builder()
            .addInterceptor(headersInterceptor)
            .addInterceptor(logging)
            .connectTimeout(30, TimeUnit.SECONDS)
            .readTimeout(30, TimeUnit.SECONDS)
            .writeTimeout(60, TimeUnit.SECONDS)
            .build()

        val safeUrl = sanitizeUrl(baseUrl) ?: sanitizeUrl(defaultBaseUrl()) ?: "http://10.0.2.2:8000/"

        try {
            val retrofit = Retrofit.Builder()
                .baseUrl(safeUrl)
                .client(client)
                .addConverterFactory(json.asConverterFactory(contentType))
                .build()

            api = retrofit.create(FactFlowApi::class.java)
        } catch (e: Exception) {
            android.util.Log.e("FactFlowApp", "Failed to build Retrofit API for $safeUrl", e)
        }
    }
}
