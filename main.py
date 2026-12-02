import csv
import os
import time
from collections import Counter
from src.btree import BTree, tr_lower
from src.bplus_tree import BPlusTree


def load_products():
    """Gerçek veri varsa onu, yoksa geliştirme test verisini yükler."""
    real_path = "data/processed/clean_products.csv"
    mock_path = "data/processed/mock_clean_products.csv"
    filepath = real_path if os.path.exists(real_path) else mock_path

    products = []
    with open(filepath, mode="r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row["price"] = float(row["price"])
            row["rating"] = float(row["rating"])
            row["review_count"] = int(row["review_count"])
            row["quality_score"] = float(row["quality_score"])
            row["sub_category"] = row.get("sub_category", "").strip()
            products.append(row)

    print(f"[BİLGİ] Veri kaynağı yüklendi: {filepath} ({len(products):,} ürün)")
    return products


def linear_search_range(products, min_price, max_price, sub_category=None):
    """Referans kıyaslama için O(N) karmaşıklığında klasik lineer tarama."""
    if sub_category is None:
        return [p for p in products if min_price <= p["price"] <= max_price]
    sub_norm = tr_lower(sub_category)
    return [
        p for p in products
        if min_price <= p["price"] <= max_price and tr_lower(p["sub_category"]) == sub_norm
    ]


def run_benchmarks(products, btree_price, bplus_price, btree_subcat, bplus_subcat):
    """Fiyat aralıkları ve Bileşik Alt Kategori indeksinde 3 algoritmayı kıyaslar."""
    test_ranges = [
        ("Dar Aralık", 150.0, 250.0),
        ("Orta Aralık", 500.0, 1000.0),
        ("Geniş Aralık", 200.0, 2500.0),
    ]

    print("\n" + "=" * 92)
    print(f"{'Sorgu Tipi':<24} | {'Bulunan':<8} | {'Lineer (ms)':<12} | {'B-Tree (ms / Düğüm)':<21} | {'B+ Tree (ms / Düğüm)'}")
    print("=" * 92)

    for label, min_p, max_p in test_ranges:
        t0 = time.perf_counter()
        res_lin = linear_search_range(products, min_p, max_p)
        t_lin = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        res_bt = btree_price.search_range(min_p, max_p)
        t_bt = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        res_bp = bplus_price.search_range(min_p, max_p)
        t_bp = (time.perf_counter() - t0) * 1000

        assert len(res_lin) == len(res_bt) == len(res_bp), "Sonuç sayıları eşleşmiyor!"

        bt_str = f"{t_bt:.3f} ms ({btree_price.visited_nodes} düğüm)"
        bp_str = f"{t_bp:.3f} ms ({bplus_price.visited_nodes} düğüm)"
        print(f"{label:<24} | {len(res_bp):<8} | {t_lin:<12.3f} | {bt_str:<21} | {bp_str}")

    # Alt Kategori + Fiyat kıyaslaması (Gerçek Amazon verisinde de otomatik çalışır)
    sub_counts = Counter(p["sub_category"] for p in products if p["sub_category"])
    if sub_counts:
        sample_sub = "Robot Süpürgeler" if "Robot Süpürgeler" in sub_counts else sub_counts.most_common(1)[0][0]
        sub_prices = sorted(p["price"] for p in products if p["sub_category"] == sample_sub)
        lo = round(sub_prices[len(sub_prices) // 4], 2)
        hi = round(sub_prices[(3 * len(sub_prices)) // 4], 2)
        sub_norm = tr_lower(sample_sub)

        t0 = time.perf_counter()
        res_lin_sub = linear_search_range(products, lo, hi, sub_category=sample_sub)
        t_lin_sub = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        res_bt_sub = btree_subcat.search_range((sub_norm, lo), (sub_norm, hi))
        t_bt_sub = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        res_bp_sub = bplus_subcat.search_range((sub_norm, lo), (sub_norm, hi))
        t_bp_sub = (time.perf_counter() - t0) * 1000

        assert len(res_lin_sub) == len(res_bt_sub) == len(res_bp_sub), "Alt kategori sonuçları eşleşmiyor!"

        print("-" * 92)
        sub_label = f"Bileşik ({sample_sub[:13]})"
        bt_str = f"{t_bt_sub:.3f} ms ({btree_subcat.visited_nodes} düğüm)"
        bp_str = f"{t_bp_sub:.3f} ms ({bplus_subcat.visited_nodes} düğüm)"
        print(f"{sub_label:<24} | {len(res_bp_sub):<8} | {t_lin_sub:<12.3f} | {bt_str:<21} | {bp_str}")

    print("=" * 92)


def interactive_recommendation(products, bplus_price, bplus_subcat):
    """Canlı sunum demosu: Bütçe, kategori ve alt kategoriye göre en güvenilir ürünleri sıralar."""
    all_categories = sorted({p["category"] for p in products if p.get("category")})
    all_subcats = sorted({p["sub_category"] for p in products if p.get("sub_category")})

    print("\n--- CANLI BÜTÇE & GÜVENİLİRLİK ÖNERİ MOTORU (Çıkış için 'q') ---")
    print("Mevcut Kategoriler:", ", ".join(all_categories))
    print("(Alt kategori listesini görmek için alt kategori satırına 'liste' yazabilirsiniz.)")

    while True:
        user_in = input("\nMinimum fiyat girin (örn. 400): ").strip()
        if user_in.lower() == "q":
            break
        try:
            min_p = float(user_in)
            max_p = float(input("Maksimum fiyat girin (örn. 1500): ").strip())
        except ValueError:
            print("Lütfen geçerli sayısal fiyat değerleri girin.")
            continue

        cat_filter = input("Ana kategori filtresi (Boş bırakılırsa tümü): ").strip()
        sub_filter = input("Alt kategori filtresi (örn. robot, kulaklık / 'liste' / Boş): ").strip()

        if tr_lower(sub_filter) == "liste":
            print("\nMevcut Alt Kategoriler:")
            print(", ".join(all_subcats))
            sub_filter = input("\nAlt kategori filtresi seçin (Boş bırakılabilir): ").strip()

        keyword = input("Ürün adı araması (Opsiyonel - Boş bırakılabilir): ").strip()

        t0 = time.perf_counter()
        if sub_filter:
            # Parça eşleşen tüm alt kategorileri bulup Bileşik B+ Tree İndeksinde O(log N + K) ara
            sub_norm = tr_lower(sub_filter)
            matched_subs = [sc for sc in all_subcats if sub_norm in tr_lower(sc)]
            matches = []
            visited_nodes = 0
            for sc in matched_subs:
                sc_n = tr_lower(sc)
                matches.extend(bplus_subcat.search_range((sc_n, min_p), (sc_n, max_p), category=cat_filter or None))
                visited_nodes += bplus_subcat.visited_nodes
            index_used = f"Bileşik B+ Tree ({len(matched_subs)} alt kategori)"
        else:
            matches = bplus_price.search_range(min_p, max_p, category=cat_filter or None)
            visited_nodes = bplus_price.visited_nodes
            index_used = "Fiyat B+ Tree"

        if keyword:
            kw_norm = tr_lower(keyword)
            matches = [m for m in matches if kw_norm in tr_lower(m["name"])]

        query_ms = (time.perf_counter() - t0) * 1000
        top_products = sorted(matches, key=lambda x: x["quality_score"], reverse=True)[:5]

        print(f"\n[{index_used}] {len(matches)} ürün {query_ms:.3f} ms içinde ({visited_nodes} düğüm gezilerek) bulundu.")
        if not top_products:
            print("Bu kriterlere uygun ürün bulunamadı.")
            continue

        print(f"{'Ürün Adı':<34} | {'Alt Kategori':<22} | {'Fiyat':<9} | {'Puan':<4} | {'Yorum':<6} | {'Skor'}")
        print("-" * 98)
        for p in top_products:
            print(
                f"{p['name'][:33]:<34} | {p['sub_category'][:21]:<22} | "
                f"{p['price']:<9.2f} | {p['rating']:<4.1f} | {p['review_count']:<6} | {p['quality_score']:.4f}"
            )


if __name__ == "__main__":
    products = load_products()

    btree_price = BTree(t=16)
    bplus_price = BPlusTree(order=32)
    btree_subcat = BTree(t=16)
    bplus_subcat = BPlusTree(order=32)

    t0 = time.perf_counter()
    for item in products:
        btree_price.insert(item["price"], item)
    bt_p_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    for item in products:
        bplus_price.insert(item["price"], item)
    bp_p_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    for item in products:
        key = (tr_lower(item["sub_category"]), item["price"])
        btree_subcat.insert(key, item)
    bt_s_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    for item in products:
        key = (tr_lower(item["sub_category"]), item["price"])
        bplus_subcat.insert(key, item)
    bp_s_ms = (time.perf_counter() - t0) * 1000

    print(f"[FİYAT İNDEKSİ]   B-Tree: {bt_p_ms:.2f} ms (H={btree_price.get_height()}, Split={btree_price.split_count}) | "
          f"B+ Tree: {bp_p_ms:.2f} ms (H={bplus_price.get_height()}, Split={bplus_price.split_count})")
    print(f"[BİLEŞİK İNDEKS]  B-Tree: {bt_s_ms:.2f} ms (H={btree_subcat.get_height()}, Split={btree_subcat.split_count}) | "
          f"B+ Tree: {bp_s_ms:.2f} ms (H={bplus_subcat.get_height()}, Split={bplus_subcat.split_count})")

    run_benchmarks(products, btree_price, bplus_price, btree_subcat, bplus_subcat)
    interactive_recommendation(products, bplus_price, bplus_subcat)