# CAN Signal Finder

Cars send their speed, turning rate and other values over an internal network called the CAN bus. The messages are plain bytes with no labels. This project works out what some of those bytes mean **without looking at the manufacturer's definitions**.

It compares the bytes with sensors that were recording in the same car at the same time (GPS, gyroscope, accelerometer). They belong to a phone-like recorder and its GPS unit, called "the phone" below. The open definitions are used only at the end, to check the answers.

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

The unexplained field is in message 186, bits 6-15. It follows forward acceleration (0.981) and has almost the same scale as the car's acceleration sensor. The second car below gives a likely answer.

## A second car

I then tried the rules on [another open recording](https://github.com/brent-stone/CAN_Reverse_Engineering): ten minutes, 414,288 messages. The log does not name the car, but 68 of its 124 message IDs also appear in the RAV4. It has no phone data, so I compared the car's own signals with each other.

- **The wheel speed rule broke.** Below about 14 km/h it showed values near 90. In the RAV4 drive the car never went below 39 km/h, so the top bit of the number never changed and the program could not see it.
- **Fixed by adding that bit.** The average difference from the car's speed message went from 27 km/h to 0.5 km/h.
- **The checksum rule held.** All 9 checksums found here use the same rule.
- **The unexplained field looks like forward acceleration.** Message 186 follows the acceleration in message 36 (0.99) and the change in speed (0.81) here too. It is probably a second copy of the same measurement.

![Wheel speed in the second car, before and after the fix](docs/second_car.png)

## Brake, gas and turn signals

A switch does not follow speed like a number does, so on/off bits need different questions. I used the second recording, because it has town driving with stops and turns.

- **Brake pedal.** Question: does the car slow down more when this bit is on? The search gave 13 groups of bits. The second group holds the bit that the reference calls `BRAKE_PRESSED` (message 548). It splits slowing down from the rest with a score of 0.98 (1 is perfect, 0.5 is a guess).
- **Gas pedal released.** Another group matches the reference name `IDL1` in message 705. The brake and gas bits were never pressed at the same time, which is what you would expect.
- **Turn signals.** Question: does one value come before left turns and another before right turns? Message 1556 was right for all 6 signalled turns, and the reference calls it `TURN_SIGNALS`.

![Brake bit and turn signals during the drive](docs/switches.png)

**How far to trust this.** I repeated the search 17 times with the motion shifted in time. The pedal search found nothing in any of them. The turn signal search still found something in 8 of the 17, once with 6 turns, the same as the real one. With so few turns it can only suggest candidates, and the reference file was needed to confirm this one. Most of the other pedal groups have no name in the reference, so I do not know what they are.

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
python second_car.py     # check on the second car (downloads a 15 MB log)
python find_switches.py  # brake, gas and turn signals in the second car
python -m pytest
```

On Windows you can double-click `setup.bat`, then `run_experiment.bat` or `run_app.bat`.

To try another segment from comma2k19:

```bash
python scripts/prepare_sample.py <segment folder> data/other.npz
python run.py data/other.npz <definition file>.dbc
```

## Limits

- The full search was run on one car and one minute of driving. The second car only checks the rules, and it seems to use the same message layout, so other brands are still untested.
- A field can miss its top bits if the drive does not cover the full range of values.
- The 0.9 and 0.7 limits were chosen while working on this recording, so they need a check on new data.
- Correlation shows that two things move together, not that they are the same. Engine torque and steering angle are examples of this here.
- Only big-endian numbers are searched. On/off signals are limited to the pedals and turn signals.
- It only reads recorded data. It does not send anything to a car.

## Data and licence

The drive is from [comma2k19](https://github.com/commaai/comma2k19) and the reference definitions are from [opendbc](https://github.com/commaai/opendbc), both MIT. The second log is GPL-3, so it is downloaded when needed and not stored here. Location data and the messages that carry the car's VIN are removed. Details are in [data/README.md](data/README.md). The code in this repository is MIT.

Built with AI-assisted coding.
