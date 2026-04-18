package com.example.sapiperahpred

import android.os.Bundle
import android.widget.ArrayAdapter
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.example.sapiperahpred.databinding.ActivityMainBinding
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import java.io.BufferedReader
import java.io.InputStreamReader
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding

    private val cowIds = mutableSetOf<String>()

    private var interpreter: Interpreter? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.main)) { v, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom)
            insets
        }

        loadCowIdsFromCsv()
        setupTfliteModel()

        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, cowIds.toList())
        adapter.setDropDownViewResource(androidx.appcompat.R.layout.support_simple_spinner_dropdown_item)
        binding.spinnerCowId.adapter = adapter

        binding.btnPredict.setOnClickListener {
            val selectedCow = binding.spinnerCowId.selectedItem.toString()
            val daysText = binding.editDays.text.toString()
            val days = daysText.toIntOrNull() ?: 7

            if (interpreter == null) {
                binding.textResult.text = "Gagal Memuat Model"
                return@setOnClickListener
            }

            runInference(selectedCow, days)
        }
    }

    private fun runInference(cowId: String, days: Int) {
        try {
            // 1. LOAD JSON PARAMS
            val jsonString = assets.open("scaler_params.json").bufferedReader().use { it.readText() }
            val params = JSONObject(jsonString)

            val windowSize = params.getInt("window")
            val nFeatures = params.getInt("n_features")
            val yMin = params.getDouble("y_min").toFloat()
            val yMax = params.getDouble("y_max").toFloat()

            val xMinArray = params.getJSONArray("X_min")
            val xMaxArray = params.getJSONArray("X_max")
            val featureNames = params.getJSONArray("feature_names")
            val encodings = params.getJSONObject("categorical_encodings")

            // 2. REPLICATE PANDAS (Feature Engineering)
            // Baca seluruh CSV, filter berdasarkan ID Sapi, dan ambil data terakhir sesuai 'windowSize'
            val cowDataLines = mutableListOf<String>()
            var headerCols: List<String> = emptyList()

            assets.open("dataset_sapi_lstm.csv").bufferedReader().use { reader ->
                headerCols = reader.readLine()?.split(",") ?: return
                var line: String?
                while (reader.readLine().also { line = it } != null) {
                    val cols = line!!.split(",")
                    if (cols[headerCols.indexOf("sapi_id")].trim() == cowId) {
                        cowDataLines.add(line!!)
                    }
                }
            }

            // Ambil hanya N data terakhir (tail)
            val lastDataLines = cowDataLines.takeLast(windowSize)
            if (lastDataLines.size < windowSize) {
                binding.textResult.text = "Data sapi ini kurang dari $windowSize hari. Tidak bisa diprediksi."
                return
            }

            // Format tanggal untuk mendapatkan bulan, hari, jam
            val dateFormat = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault())
            val calendar = Calendar.getInstance()

            // Buat array 2D untuk menyimpan window saat ini (mirip numpy array)
            var currentWindow = Array(windowSize) { FloatArray(nFeatures) }

            for (i in 0 until windowSize) {
                val rowData = lastDataLines[i].split(",")

                // Ekstrak fitur tanggal secara manual (seperti pd.to_datetime di Python)
                val dateStr = rowData[headerCols.indexOf("tgl_pemerahan")]
                val date = dateFormat.parse(dateStr)
                calendar.time = date!!

                val bulan = calendar.get(Calendar.MONTH) + 1 // Calendar.MONTH mulai dari 0
                val jam = calendar.get(Calendar.HOUR_OF_DAY)
                // Python dayofweek (Senin=0, Minggu=6). Java (Minggu=1, Senin=2).
                var hariMinggu = calendar.get(Calendar.DAY_OF_WEEK) - 2
                if (hariMinggu < 0) hariMinggu = 6

                // Isi nilai setiap fitur sesuai urutan di feature_names
                for (f in 0 until nFeatures) {
                    val featureName = featureNames.getString(f)
                    var rawValue = 0f

                    when (featureName) {
                        "bulan" -> rawValue = bulan.toFloat()
                        "hari_minggu" -> rawValue = hariMinggu.toFloat()
                        "jam" -> rawValue = jam.toFloat()
                        else -> {
                            val colIndex = headerCols.indexOf(featureName)
                            if (colIndex != -1) {
                                val strVal = rowData[colIndex]
                                rawValue = strVal.toFloatOrNull() ?: 0f
                            } else {
                                // Jika nama kolom mirip dengan yang butuh encoding (misal jenis_sapi_enc)
                                val originalName = featureName.replace("_enc", "")
                                val origColIndex = headerCols.indexOf(originalName)
                                if (origColIndex != -1 && encodings.has(originalName)) {
                                    val textVal = rowData[origColIndex].lowercase().trim()
                                    val map = encodings.getJSONObject(originalName)
                                    rawValue = if (map.has(textVal)) map.getDouble(textVal).toFloat() else 0f
                                }
                            }
                        }
                    }

                    // MIN-MAX SCALING
                    val xMin = xMinArray.getDouble(f).toFloat()
                    val xMax = xMaxArray.getDouble(f).toFloat()
                    val scaledValue = (rawValue - xMin) / (xMax - xMin + 1e-7f)

                    currentWindow[i][f] = scaledValue
                }
            }

            // 3. RECURSIVE PREDICTION LOOP
            val predictions = mutableListOf<Float>()
            var totalMilk = 0f

            for (d in 0 until days) {
                // TFLite butuh array 3D: [1 batch][window size][n features]
                val inputTensor = arrayOf(currentWindow)
                val outputTensor = arrayOf(FloatArray(1)) // Output shape [1][1]

                // Jalankan Prediksi!
                interpreter?.run(inputTensor, outputTensor)
                val predScaled = outputTensor[0][0]

                // Kembalikan ke skala liter asli (Inverse Scale)
                var predLiter = predScaled * (yMax - yMin) + yMin
                if (predLiter < 0f) predLiter = 0f // max(0, pred) dari Python

                predictions.add(predLiter)
                totalMilk += predLiter

                // ROLLING WINDOW (Geser data ke atas, masukkan prediksi baru di bawah)
                for (w in 0 until windowSize - 1) {
                    currentWindow[w] = currentWindow[w + 1].clone()
                }

                val newRow = currentWindow[windowSize - 1].clone()
                newRow[0] = predScaled // Asumsi 'jumlah_susu' ada di index 0 seperti di Python
                currentWindow[windowSize - 1] = newRow
            }

            // 4. TAMPILKAN HASIL
            displayResults(predictions, totalMilk)
        } catch (e: Exception) {
            binding.textResult.text = "Error saat memproses prediksi:\n${e.message}\n${e.stackTraceToString()}"
        }
    }

    private fun displayResults(preds: List<Float>, total: Float) {
        val sb = StringBuilder()
        sb.append(String.format("%-8s | %-12s\n", "Hari", "Prediksi (L)"))
        sb.append("-".repeat(25)).append("\n")

        for ((index, p) in preds.withIndex()) {
            sb.append(String.format("Hari %-3d | %10.2f L\n", index + 1, p))
        }

        sb.append("-".repeat(25)).append("\n")
        sb.append(String.format("TOTAL: %.2f Liter", total))

        binding.textResult.text = sb.toString()
    }

    private fun setupTfliteModel() {
        try {
            val tfliteModel = FileUtil.loadMappedFile(this, "milk_lstm.tflite")
            interpreter = Interpreter(tfliteModel, Interpreter.Options())
        } catch (e: Exception) {
            binding.textResult.text = "Gagal Memuat Model ${e.message}"
        }
    }

    private fun loadCowIdsFromCsv() {
        try {
            val inputStream = assets.open("dataset_sapi_lstm.csv")
            val reader = BufferedReader(InputStreamReader(inputStream))

            val headerLine = reader.readLine() // Read the first row (headers)
            val columns = headerLine?.split(",") ?: return
            val cowIdIndex = columns.indexOf("sapi_id") // Find which column has the ID

            if (cowIdIndex == -1) {
                binding.textResult.text = "Error: Kolom 'sapi_id' tidak ditemukan di CSV."
                return
            }

            var line: String?
            // Read line by line until the end
            while (reader.readLine().also { line = it } != null) {
                val tokens = line!!.split(",")
                if (tokens.size > cowIdIndex) {
                    val cowId = tokens[cowIdIndex].trim()
                    cowIds.add(cowId) // Add to our set (Set automatically prevents duplicates!)
                }
            }
            reader.close()
        } catch (e: Exception) {
            binding.textResult.text = "Gagal memuat CSV: ${e.message}"
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        // Jangan lupa tutup model saat aplikasi ditutup untuk hemat memori
        interpreter?.close()
    }
}