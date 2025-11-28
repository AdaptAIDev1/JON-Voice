import pyaudio

p = pyaudio.PyAudio()

# Loop through all audio devices and print the ones that have input channels
for i in range(p.get_device_count()):
    info = p.get_device_info_by_index(i)
    if info.get('maxInputChannels') > 0:
        print(f"Input Device id {i} - {info.get('name')}")

