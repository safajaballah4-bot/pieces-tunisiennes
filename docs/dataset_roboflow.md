# Roboflow datasets checked (Phase 2)

## 1. tunisian-currency-detection (ahmed): NOT USABLE
- 423 images, 2 versions, CC BY 4.0, classes 5, 10, 20, 50, objects
- 20 images checked: banknotes = 20, coins = 0
- Conclusion: banknote dataset only

## 2. coins-tunisia (coins)
- 60 images, 2 versions, CC BY 4.0, classes 100, 50, 500
- Several coins on a dark background, frames from a WhatsApp video (near-duplicates likely)
- Author's mAP50 99.5% is not our result and is probably inflated

## 3. monnaie-tunisienne (chaima30)
- 14 images, 1 version, CC BY 4.0, classes 50, 100, 200, 500, 1000, 2000, 5000
- Single-coin close-ups, about 2 per class, origin of images unknown

## 4. tunisian-coin-counter (karim merchaoui)
- 15 images, 3 versions, CC BY 4.0, classes 1dt, 5dt (group "Coins")
- Mixed screenshots and collages, some banknotes, updated 3 years ago

## Decision
- None is enough alone: at most 89 images, mixed styles, different label names, near-duplicates
- We photograph our own coins (Phase 3); these are reference or optional extra data
- The test set uses only our own photos