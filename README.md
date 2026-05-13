# Auto Image Organizer

Windows'ta `Downloads` klasorunu izleyip yeni gelen gorselleri otomatik olarak kategorilere ayiran Python projesi.

## Ne Yapar?

- `Downloads` klasorunu gercek zamanli izler.
- Yeni gelen gorselleri (`jpg`, `jpeg`, `png`, `gif`, `bmp`, `tiff`, `webp`) siniflandirir.
- Sonucu `Downloads/Images/<Kategori>` altina tasir.
- Dosya adinda cakisma varsa otomatik olarak `_1`, `_2` gibi eklerle yeniden adlandirir.
- Islemleri `image_organizer.log` dosyasina yazar.

## Kullanilan Teknolojiler

- `watchdog` (dosya sistemi izleme)
- `Pillow` (gorsel okuma)
- `CLIP` + `torch` (tercihli siniflandirma)
- `tensorflow` (yedek model)
- `scikit-learn` (mevcut gorsellerle baslangic kumelendirme)

## Gereksinimler

- Python `3.11+` (projede test edilen surum)
- Windows (proje akisinda `Downloads` klasoru ve startup scriptleri Windows odakli)

## Kurulum

```bash
pip install -r requirements.txt
```

## Calistirma

Projeyi aktif olarak calistiran ana dosya:

```bash
python auto_image_organizer_dynamic.py
```

Calistiktan sonra arka planda `Downloads` klasorunu izler.

## Cikti Yapisi

Ornek klasor yapisi:

```text
Downloads/
  Images/
    Hayvan/
    Doga/
    Oyun/
    Samurai/
    Others/
```

## Durdurma

Terminalde calisan sureci `Ctrl + C` ile durdurabilirsiniz.

## Startup Notu

Repodaki `setup_organizer.py` ve `install_organizer.bat` dosyalari eski dosya adlarini (`auto_image_organizer.py` / `auto_image_organizer_no_console.py`) referansliyor olabilir. Bu nedenle guvenilir baslangic icin once manuel calistirip dogrulama yapmaniz onerilir.

## Sorun Giderme

- Log dosyasi: `image_organizer.log`
- TensorFlow/CLIP ilk acilista model yuklerken gecikme yapabilir.
- Dosya tasinmiyorsa dosyanin baska bir uygulamada acik olmadigini kontrol edin.