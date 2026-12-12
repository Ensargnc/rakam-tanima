# Ağı Kendi El Yazınla Eğitmek: Tasarım

Tarih: 2026-12-13

## Neden
Ağın öğrenmesini canlı görmek ve kullanıcının el yazısına alışmasını
izlemek. Öğrenme amaçlı. `geri()` ve `guncelle()` fonksiyonlarının gerçek
zamanda çalıştığını gözle görmek, sonra da gelişmeyi sayıyla ölçmek.

## Hedefler
- Çizim penceresinde "Bu rakam: 0 1 2 ... 9" düğmeleri. Basınca çizim o
  etiketle kaydedilir ve ağ o anda birkaç adım öğrenir. Ekranda o rakamın
  olasılığı önce/sonra gösterilir (ör. "7: %12 → %89").
- Ağ yanılmadıysa da doğru rakama basmak mümkün. Bu çizimi kaydeder ve
  öğrenmeyi pekiştirir. Böylece ölçüm için veri de birikir.
- Felaket unutmayı önlemek için her öğrenme adımında kullanıcının
  çizimlerine rastgele MNIST örnekleri karıştırılır.
- `olc.py`: ağın kullanıcının el yazısında ne kadar iyileştiğini dürüstçe ölçer.

## Hedef dışı
- Veri çoğaltma (çizimi döndürme/kaydırma), ağ yapısını değiştirmek, web sürümü.

## Olmaması gerekenler
- Orijinal `agirliklar.npz` dosyasının değişmesi. Kişisel ağ ayrı bir dosyada durur.
- Ölçümün kendini kandırması: ağın öğrendiği çizimlerle test edilmesi.

## Yaklaşımlar
- **A) Canlı öğrenme (SEÇİLDİ):** düğmeye basınca anında öğrenir, değişim görülür.
- **B) Önce topla, sonra eğit:** ölçülebilir ama etkileşimsiz.
- Kullanıcı A'yı ve ek olarak B'deki ölçme fikrini (`olc.py`) seçti.

## Kararlar (Claude'un önerisi, düzeltilebilir)
- **Dosyalar:**
  - `veri.py`'ye yeni sabitler: `KISISEL_VERI_YOLU` (`kisisel_veri.npz`, X ve y
    dizileri) ve `KISISEL_AGIRLIK_YOLU` (`agirliklar-kisisel.npz`). Her ikisi
    de proje klasöründe ve `.gitignore` içinde.
  - `kisisel.py`: hesap kısmı (pencereden bağımsız, testli):
    - çizimleri ekleme ve okuma,
    - `canli_ogren(...)`: bir düzeltmeden öğrenir. Her adımın batch'i şunlardan
      oluşur: yeni çizim, kullanıcının önceki çizimlerinden rastgele birkaç
      tane ve rastgele MNIST örnekleri. Birkaç gradyan adımı atılır.
    - `ince_ayar(...)`: ölçüm için toplu sürüm, aynı karıştırma mantığıyla.
  - `cizim.py` değişir: açılışta kişisel ağ varsa onu, yoksa orijinali
    yükler. Hangi ağın kullanıldığı ve kaç çizimden öğrendiği başlıkta
    yazar. "Bu rakam:" düğme satırı eklenir. Her öğrenmeden sonra kişisel
    ağırlıklar kaydedilir.
  - `olc.py`: kullanıcının çizimlerini rastgele (sabit tohumla) %80 eğitim,
    %20 test olarak ayırır. Orijinal ağdan başlayıp sadece %80 ile ince ayar
    yapar. Sonra şunları tablo halinde yazar:
    - %20'lik kendi çizimlerinde: orijinal ağın doğruluğu ve ince ayarlı ağın doğruluğu
    - MNIST test setinde: iki ağın doğruluğu (unutma oldu mu?)
    En az 20 çizim yoksa "en az 20 çizim gerekli, şu an N" der.
- **Testler:** canlı öğrenmeden sonra düzeltilen rakamın olasılığı artmalı.
  Birçok düzeltmeden sonra MNIST doğruluğu belirgin şekilde düşmemeli (unutma
  testi). Kayıt/okuma, `olc.py` hesabı ve az çizim mesajı da testli olacak.

## Kurucuya kalanlar
- Canlı öğrenmedeki adım sayısı, öğrenme hızı ve karışım oranları. Bunlar
  testlerdeki "olasılık artar" ve "unutma yok" ölçütlerine göre seçilir.
- Düğmelerin yerleşimi ve önce/sonra gösteriminin biçimi.
