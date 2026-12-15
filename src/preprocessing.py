import os
import pandas as pd
import numpy as np

# dosya yolları
ham_dosya = "data/raw/Amazon-Products.csv"
cikti_dosya = "data/processed/clean_products.csv"

# --- OYNANACAK AYARLAR ---
# target (başarılı/riskli) oranını değiştirmek için bu ikisiyle oyna
hedef_min_puan = 4     # örn: 4.0 yaparsan Target 1 oranı artar
hedef_min_yorum = 20    # sabit sayı yerine medyan kullanmak istersen None yaz

# quality_score ağırlıkları (ikisinin toplamı 1.0 olmalı)
puan_agirligi = 0.5
yorum_agirligi = 0.5

# iki kademeli alt kategori IQR çarpanları
iqr_normal_carpan = 1.5   # yorumsuz ürünler bu sınırın dışındaysa silinir
iqr_ekstrem_carpan = 3.0  # yorumlu ürünler en fazla bu sınıra kadar korunur
# -------------------------


# fiyattaki rupi, dolar, virgül vs. temizleyip float yapma fonksiyonu
def fiyat_temizle(sutun):
    temiz = sutun.astype(str).str.replace(",", "", regex=False) #burda gelen tüm ifadeleri metne(str) çevir demek ve binlik olan ,ü sil yerine null hiçbi şey atama denir 
    temiz = temiz.str.replace(r"[^\d.]", "", regex=True) #burda \d.(0-9 arası rakamlar demek . ise ondalık noktasıdır) ^ ise bunlar hariç her şeyi sil temizle demektir yani burda sadece rakamlar ve ondalık noktası kalcak
    return pd.to_numeric(temiz, errors="coerce") #elimizde kalan rakam hala str bi değer gibi okunur bu yüzden pd.to_numeric diyerek bunu gerçek bir sayıya çeviriyoruz errors=coerce ise free olan değerleri NanN yani boş olarak damgalar program çökmesin diye
# 0-1 arası min-max normalizasyon
def minmax_normalizasyon(sutun):
    en_kucuk = sutun.min()
    en_buyuk = sutun.max()
    if en_buyuk == en_kucuk:
        return pd.Series(0.0, index=sutun.index)
    return (sutun - en_kucuk) / (en_buyuk - en_kucuk)


# 1. Ham veriyi okuma
df = pd.read_csv(ham_dosya)
ilk_satir_sayisi = len(df)

# bazen csv'den gereksiz Unnamed: 0 sütunu geliyor, varsa siliyoruz
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# 2. name sütununu ham veriden alıp başındaki sonundaki boşlukları temizleme
df["name"] = df["name"].astype(str).str.strip()  #burda namelerin hepsini str metin değerine çevirir ardından .strip() ile ismin başı ve sonundaki boşlukları temizler
df.loc[df["name"].isin(["", "nan", "None"]), "name"] = pd.NA #burda ismin "" none veya nan mı diye soruyo evet cevabı gelirse bunların yerine pandasın resmi boş(pd.Na) demek olan etiketi atıyo

# fiyat sütunlarını temizleme (indirimli fiyat yoksa normal fiyatı alıyoruz)
normal = fiyat_temizle(df["actual_price"]) #fiyat temizle fonksiyonu çalışır virgülleri ve para birimlerini temizler
# puan ve yorum sayısındaki bozuk metinleri ('Get', 'FREE' vs.) NaN yapıp sayısala çevirme
df["rating"] = pd.to_numeric(df["ratings"], errors="coerce") #ham puan satırını sayıya çevirip yeni sütuna alır
df.loc[(df["rating"] < 0) | (df["rating"] > 5), "rating"] = pd.NA  # puanı 0 dan küçük veya 5ten büyükse bunu boş bırak nan al demektir
df["review_count"] = pd.to_numeric(  
    df["no_of_ratings"].astype(str).str.replace(",", "", regex=False),
    errors="coerce"
)

# 3. Eksik ve tekrarlı satırları silme
onceki = len(df)
df = df.dropna(subset=["name", "price", "main_category", "sub_category"]).copy() #burda drop na boş olan ürün varsa sil demektir parentez içindeki kategorilerden biri bile boşsa ürün silinir
silinen_eksik = onceki - len(df) #sayım işlemi yapılır 

onceki = len(df)
df = (
    df.sort_values("review_count", ascending=False)
    .drop_duplicates(subset=["name", "main_category", "sub_category", "price"]) #parentez içindeki değerleri birebir aynı olan ürünleri belirler ve aynı ürününden 1 tanesini tutar kalan kopyalarını siler
    .copy() #anaveriyle karışmasın diye .copy uzantısı üzerinde çalışırız yoksa veri durmadan ana veriyle karıştı diye hata verirs
)

silinen_tekrar = onceki - len(df)

# fiyatı 0 veya negatif olan hatalı ürünleri silme
onceki = len(df)
df = df[df["price"] > 0].copy()
silinen_sifir_fiyat = onceki - len(df)

# 4. İki kademeli alt kategori bazlı IQR (1.5x ve 3.0x)  
alt_kat_q1 = df.groupby("sub_category")["price"].quantile(0.25)    #alt IQR bulur sub category
alt_kat_q3 = df.groupby("sub_category")["price"].quantile(0.75)    #üst IQR bulur sub category
alt_kat_iqr = alt_kat_q3 - alt_kat_q1                              #IQR hesaplar üst - alt sub category

# 1.5x IQR sınırları
alt_sinir_1_5 = alt_kat_q1 - iqr_normal_carpan * alt_kat_iqr        
ust_sinir_1_5 = alt_kat_q3 + iqr_normal_carpan * alt_kat_iqr

# 3.0x IQR sınırları (aşırı uç tavanı)
alt_sinir_3_0 = alt_kat_q1 - iqr_ekstrem_carpan * alt_kat_iqr
ust_sinir_3_0 = alt_kat_q3 + iqr_ekstrem_carpan * alt_kat_iqr

satir_alt_1_5 = df["sub_category"].map(alt_sinir_1_5)   # .map() komutu aynı üründen binlerce var bunların karşısına direkt o sub catın değerini yazar
satir_ust_1_5 = df["sub_category"].map(ust_sinir_1_5)
satir_alt_3_0 = df["sub_category"].map(alt_sinir_3_0)
satir_ust_3_0 = df["sub_category"].map(ust_sinir_3_0)

normal_aralikta = (df["price"] >= satir_alt_1_5) & (df["price"] <= satir_ust_1_5)   
ekstrem_aralikta = (df["price"] >= satir_alt_3_0) & (df["price"] <= satir_ust_3_0)
yorumu_var = df["review_count"].fillna(0) > 0   # .fillna(0) yorumu olmayan yani NaN ürünlere otomatik olarak 0 yorum veriyor karşılaştırma yapılabilmesi için

# rapor ve inceleme için adetleri ve örnek ürünleri silmeden önce ayırıyoruz
korunan_premium_mask = (~normal_aralikta) & ekstrem_aralikta & yorumu_var  #~ işareti değil işaretidir
silinen_yorumsuz_iqr_mask = (~normal_aralikta) & (~yorumu_var)
#silinen_ekstrem_yorumlu_mask = (~ekstrem_aralikta) & yorumu_var

korunan_premium_sayisi = int(korunan_premium_mask.sum())     # .sum() komutu np.int64 sayısı tipini kullandığı için komutun başına fazladan int ekliyoruz pyhton tipinde integera çevirsin diye
silinen_yorumsuz_iqr = int(silinen_yorumsuz_iqr_mask.sum())  # .sum() komutu bu kategoride kaç ürün var diye sayar
#silinen_ekstrem_yorumlu = int(silinen_ekstrem_yorumlu_mask.sum())

korunan_premium_ornek = df[korunan_premium_mask].sort_values("price", ascending=False).head(10)     # sort_values ürünleri fiyatına göre sıralar ve gösterir
#silinen_ekstrem_ornek = df[silinen_ekstrem_yorumlu_mask].sort_values("price", ascending=False).head(10) # .head(10) en pahalı 10 ürünü tutar ve saklar

# filtreyi uygula: 1.5x içindekiler VEYA (3.0x içinde olup yorumu olanlar) kalsın SİLME İŞLEMİ TAM OLARAK BURDA OLUR BURDAN ÖNCE HEP AYIRDIK SAYDIK vs.
onceki = len(df)   
df = df[normal_aralikta | (ekstrem_aralikta & yorumu_var)].copy()
silinen_aykiri_toplam = onceki - len(df)  # işlemden önceki satır sayısından işlemden sonraki satır sayısını çıkarır kaç ürün silinmiş onu bulur

# Çok az ürünü kalan niş alt kategorileri temizle (en az 20 ürün)
onceki = len(df)
alt_kat_sayilari = df["sub_category"].value_counts()  #her alt kategoride kaç ürün kalmış onu sayar
gecerli_alt_katlar = alt_kat_sayilari[alt_kat_sayilari >= 20].index  # alt katlarda 20den az ürün kalmışsa makine öğrenmesi için yeterli veri yok diye siler .index ise sadece geçerli kategorileri tutar
df = df[df["sub_category"].isin(gecerli_alt_katlar)].copy()  # alt kategorilere senin sınıfın geçerlide mi diye sorar evetse true alır tutar değilse false alır ve kategoriyi siler
silinen_az_urunlu_kat = onceki - len(df)       #bu adımda kaç satır silindiğini tutar


# 5. Hedef sınıfı (target) oluşturma

kullanilan_min_yorum = hedef_min_yorum   # yukarıda tanımladığımız 20 yorum barajını alır

df["target"] = (
    (df["rating"].fillna(0) >= hedef_min_puan)  #ürünün puanı 4 den fazla mı diye bakar
    & (df["review_count"].fillna(0) >= kullanilan_min_yorum) #yorum sayısı 20den fazla mı diye bakar
).astype(int)  # .astype(int) true false değerini 1 ve 0 a çevirir çünkü makineler sadece 1 ve 0 ı okur true ve false ı okuyamaz

# 6. Eksik yorum ve puanları yönetme
# hiç yorum gelmemiş ürünlerin yorumunu ve puanını otomatik medyanla doldurmuyoruz, 0 bırakıyoruz
yorumu_olmayanlar = df["review_count"].isna() | (df["review_count"] == 0) # yorumu 0 olan veya boş olan ürünleri 0 yapar 
sifir_birakilan_yorum = int(df["review_count"].isna().sum())  # yorumu 0 olan ürünleri sayar rapora yazabilmek için 
df["review_count"] = df["review_count"].fillna(0).astype(int)  #pandas Nan olan yani yorumsuz ürünleri 5.0 gibi float değerlerde tutar bunu interegera çevirmek için .astpye(int) kullanıyoruz

sifir_birakilan_puan = int((yorumu_olmayanlar & df["rating"].isna()).sum())    # bu iki şarta uyan puanı 0.0 yapılacak kaç satır var onu sayar .sum() ile sayar
df.loc[yorumu_olmayanlar & df["rating"].isna(), "rating"] = 0.0     #tabloda bu şartı sağlayan ürünlere gider ve puanına 0.0 yazar çünkü puan

# sadece yorumu olduğu halde puanı eksik kalmış ürün varsa alt kategori medyanıyla dolduruyoruz
doldurulan_puan = int(df["rating"].isna().sum())
if doldurulan_puan > 0:
    alt_kat_medyan = df[df["rating"] > 0].groupby("sub_category")["rating"].median() #ratingin 0dan büyük mü diye sorar ardından sub cat rating medyanını belirler
    df["rating"] = df["rating"].fillna(df["sub_category"].map(alt_kat_medyan)) #boş olan puanlı ürünleri üst satırda belirlediğimiz medyanı .map() ile buraya atar puanını doldurur
    genel_medyan = df.loc[df["rating"] > 0, "rating"].median()
    df["rating"] = df["rating"].fillna(genel_medyan)

# 7. Binning (Kova Metodu) ile fiyat segmenti oluşturma
df["price_segment"] = pd.qcut( 
    df["price"],
    q=3,
    labels=["Ekonomik", "Orta", "Premium"]
)

# 8. Min-Max normalizasyonu ile ağırlıklı quality_score hesaplama
norm_puan = minmax_normalizasyon(df["rating"])
norm_yorum = minmax_normalizasyon(np.log1p(df["review_count"]))
df["quality_score"] = (puan_agirligi * norm_puan + yorum_agirligi * norm_yorum).round(4)

# 9. Sütunları düzenleyip kaydetme (name başta, target en sonda)
son_df = df[[
    "name",
    "main_category",
    "sub_category",
    "price",
    "rating",
    "review_count",
    "price_segment",
    "quality_score",
    "target"
]].rename(columns={"main_category": "category"})

os.makedirs("data/processed", exist_ok=True)
son_df.to_csv(cikti_dosya, index=False)

# 10. Raporlama kısmı
son_satir_sayisi = len(son_df)
basarili_sayisi = int((son_df["target"] == 1).sum())
riskli_sayisi = int((son_df["target"] == 0).sum())

print("--- VERI TEMIZLEME RAPORU ---")
print("Ham veri satır sayısı:", ilk_satir_sayisi)
print("Silinen eksik (name/fiyat/kategori) satır:", silinen_eksik)
print("Silinen tekrarlı satır:", silinen_tekrar)
print("Silinen fiyatı <= 0 olan satır:", silinen_sifir_fiyat)
print(f"Alt kategori bazlı IQR uygulanan kategori sayısı: {alt_kat_iqr.shape[0]}")
print(f"1.5x - 3.0x arası yorumlu olduğu için KORUNAN premium satır: {korunan_premium_sayisi}")
print(f"1.5x dışı ve yorumsuz olduğu için SİLİNEN satır: {silinen_yorumsuz_iqr}")
print(f"3.0x üstü aşırı uç olduğu için SİLİNEN yorumlu satır: {silinen_ekstrem_yorumlu}")
print("Toplam silinen IQR aykırı satır:", silinen_aykiri_toplam)
print("Yorumu olmadığı için 0 bırakılan yorum:", sifir_birakilan_yorum)
print("Yorumu olmadığı için 0 bırakılan puan:", sifir_birakilan_puan)
print("Yorumu olup medyanla doldurulan eksik puan:", doldurulan_puan)
print("----------------------------")
print("Kalan son satır sayısı:", son_satir_sayisi)
print(f"Target 1 (Başarılı): {basarili_sayisi} (%{basarili_sayisi / son_satir_sayisi * 100:.2f})")
print(f"Target 0 (Riskli): {riskli_sayisi} (%{riskli_sayisi / son_satir_sayisi * 100:.2f})")
print(f"Target şartı: rating >= {hedef_min_puan} ve review_count >= {kullanilan_min_yorum}")
print(f"Quality Score ağırlıkları: puan={puan_agirligi}, yorum={yorum_agirligi}")
print("Kaydedilen dosya:", cikti_dosya)

print("\n--- [INCELEME] 1.5x-3.0x ARASI KORUNAN EN PAHALI 10 PREMIUM URUN ---")
for _, r in korunan_premium_ornek.iterrows():
    print(f"Fiyat: {r['price']:>10.2f} | Yorum: {int(r['review_count']):>6} | Puan: {r['rating']} | [{r['sub_category']}] {r['name'][:45]}")

print("\n--- [INCELEME] 3.0x USTU SILINEN EN PAHALI 10 YORUMLU URUN ---")
#for _, r in silinen_ekstrem_ornek.iterrows():
  #  print(f"Fiyat: {r['price']:>10.2f} | Yorum: {int(r['review_count']):>6} | Puan: {r['rating']} | [{r['sub_category']}] {r['name'][:45]}")