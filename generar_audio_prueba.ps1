# Genera prueba.wav (16 kHz, mono) con la voz española de Windows, para probar la demo
# sin micrófono. Las pausas están elegidas para ver cada caso del segmentador:
#   - pausas de 2 s (>= tau = 1.5 s) que cierran frases;
#   - una pausa de 0.8 s (< tau) que NO cierra;
#   - un "Sí." corto (< L_min = 8 palabras) seguido de pausa: se une a la frase siguiente;
#   - un monólogo largo sin pausas para llegar a L_max = 64 palabras.
# Uso: powershell -ExecutionPolicy Bypass -File generar_audio_prueba.ps1 [-Salida prueba.wav] [-Voz "Microsoft Helena Desktop"]
param(
    [string]$Salida = (Join-Path $PSScriptRoot "prueba.wav"),
    [string]$Voz = "Microsoft Helena Desktop"
)
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice($Voz)
$s.Rate = 0
$formato = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$s.SetOutputToWaveFile($Salida, $formato)

$ssml = @'
<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="es-ES">
Ayer estuve leyendo sobre Machu Picchu, la ciudadela inca que está en Cusco y que fue construida en el siglo quince.
<break time="2000ms"/>
Sí.
<break time="2000ms"/>
Dicen que Hiram Bingham la dio a conocer al mundo en mil novecientos once, aunque los campesinos de la zona ya la conocían.
<break time="800ms"/>
Y también leí que está a unos dos mil cuatrocientos metros sobre el nivel del mar.
<break time="2000ms"/>
Cambiando de tema, ¿tú sabes cómo funciona la fotosíntesis en las plantas?
<break time="2000ms"/>
Bueno, por lo que recuerdo del colegio, las plantas toman la luz del sol con la clorofila que tienen en las hojas, absorben dióxido de carbono del aire y agua desde las raíces, y con esa energía fabrican glucosa, que usan como alimento para crecer, y además liberan oxígeno a la atmósfera, que es justamente el oxígeno que nosotros respiramos todos los días, por eso se dice que los bosques y las algas del océano son tan importantes para la vida en el planeta.
<break time="2000ms"/>
</speak>
'@
$s.SpeakSsml($ssml)
$s.Dispose()
Write-Output "Generado: $Salida"
