# CAN Signal Finder

Cars send their speed, turning rate and other values over an internal network called the CAN bus. The messages are plain bytes with no labels. This project works out what some of those bytes mean **without looking at the manufacturer's definitions**.

It compares the bytes with sensors in a phone that was recording in the same car (GPS, gyroscope, accelerometer). The open definitions are used only at the end, to check the answers.

![Decoded signals next to the phone sensors](docs/decoded_signals.png)

## Results

One 60-second drive in a 2017 Toyota RAV4: 53,680 messages with 87 different IDs. The search was fitted on the first two thirds and checked on the rest.

| Signal | Message, bits | Correlation on unseen part | Scale found | Scale in the reference |
|---|---|---|---|---|
| Speed | 180, 43-55 | 0.999 | 0.0100 km/h | 0.01 km/h |
| Four wheel speeds | 170, four fields | 0.999 | 0.0101 km/h | 0.01 km/h |
| Forward acceleration | 36, 22-31 | 0.982 | 0.0359 m/s² | 0.0359 m/s² |
| Turning rate | 36, 6-15 | 0.924 | 0.226 deg/s | 0.244 deg/s |
| Side acceleration (weaker) | 36, 38-47 | 0.723 | 0.032 m/s² | 0.0359 m/s² |

- **10 strong matches.** 7 are the right signal. 2 are engine torque, which rises and falls with acceleration but is not the same thing. 1 is not described in either reference file.
- **The last bit was exact for all 8 correct fields.** The first bit was exact for 3 of them. The five speed fields start two or three bits late, because the top bits never changed in this drive.
- **13 checksums solved**, each with a 100% match. All use the same rule: data bytes + message ID + length, last 8 bits. 12 match the reference. Message 562 has its checksum in a different byte than the reference says.
- **No false alarms** in 13 control runs, where the phone data was shifted in time so that no real link was left.

The unexplained field is in message 186, bits 6-15. It follows forward acceleration (0.981) and has almost the same scale as the car's acceleration sensor. I could not confirm what it is.

## How it works

1. **Checksums.** Simple rules are tested on the last byte of each message. Checksum bytes are then hidden, because they copy the rest of the message.
2. **Search.** Every group of 6 to 16 neighbouring bits is read as a number and compared with each phone sensor. Small time delays are allowed.
3. **Edges.** In a number, low bits change more often than high bits. That pattern shows where a field ends.
4. **Check on unseen data.** Scale and offset are fitted on the first part of the drive and tested on the last part. A match is "strong" if both correlations are at least 0.9 and "possible" from 0.7.

![How often each bit changes](docs/bit_map.png)

## Run it

Python 3.11 or newer.

```bash
pip install -r requirements.txt
python run.py            # full experiment, about a minute
streamlit run app.py     # look at the signals
python -m pytest
```

On Windows you can double-click `setup.bat`, then `run_experiment.bat` or `run_app.bat`.

To try another segment from comma2k19:

```bash
python scripts/prepare_sample.py <segment folder> data/other.npz
python run.py data/other.npz <definition file>.dbc
```

## Limits

- One car and one minute of driving. I have not tested it on another car.
- The 0.9 and 0.7 limits were chosen while working on this recording, so they need a check on new data.
- Correlation shows that two things move together, not that they are the same. Engine torque and steering angle are examples of this here.
- Only big-endian numbers are searched. On/off signals such as doors or lights are not covered.
- It only reads recorded data. It does not send anything to a car.

## Data and licence

The drive is from [comma2k19](https://github.com/commaai/comma2k19) and the reference definitions are from [opendbc](https://github.com/commaai/opendbc), both MIT. Location data and the messages that carry the car's VIN are removed. Details are in [data/README.md](data/README.md). The code in this repository is MIT.

Built with AI-assisted coding.
