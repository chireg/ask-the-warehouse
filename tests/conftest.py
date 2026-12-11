"""Shared fixtures: a tiny copy of the Olist CSVs, with the same headers and quirks."""

import os
from pathlib import Path

import pytest

# Tests must never download models; anything that needs one has to be faked.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

CSVS = {
    "olist_customers_dataset.csv": (
        '"customer_id","customer_unique_id","customer_zip_code_prefix","customer_city","customer_state"\n'
        '"c1","u1","01037",sao paulo,SP\n'
        '"c2","u1","13023",campinas,SP\n'
        '"c3","u2","20000",rio de janeiro,RJ\n'
    ),
    "olist_geolocation_dataset.csv": (
        '"geolocation_zip_code_prefix","geolocation_lat","geolocation_lng","geolocation_city","geolocation_state"\n'
        '"01037",-23.54,-46.63,sao paulo,SP\n'
    ),
    "olist_orders_dataset.csv": (
        '"order_id","customer_id","order_status","order_purchase_timestamp","order_approved_at",'
        '"order_delivered_carrier_date","order_delivered_customer_date","order_estimated_delivery_date"\n'
        "o1,c1,delivered,2017-10-02 10:56:33,2017-10-02 11:07:15,2017-10-04 19:55:00,2017-10-10 21:25:13,2017-10-18 00:00:00\n"
        "o2,c2,delivered,2018-01-05 09:00:00,2018-01-05 10:00:00,2018-01-06 10:00:00,2018-01-20 10:00:00,2018-01-15 00:00:00\n"
        "o3,c3,canceled,2018-02-01 09:00:00,,,,2018-02-20 00:00:00\n"
    ),
    "olist_order_items_dataset.csv": (
        '"order_id","order_item_id","product_id","seller_id","shipping_limit_date","price","freight_value"\n'
        "o1,1,p1,s1,2017-10-05 09:45:35,58.90,13.29\n"
        "o1,2,p2,s2,2017-10-05 09:45:35,10.00,2.00\n"
        "o2,1,p3,s1,2018-01-08 09:45:35,100.00,20.00\n"
    ),
    "olist_order_payments_dataset.csv": (
        '"order_id","payment_sequential","payment_type","payment_installments","payment_value"\n'
        "o1,1,credit_card,8,84.19\n"
        "o2,1,boleto,1,120.00\n"
    ),
    "olist_order_reviews_dataset.csv": (
        '"review_id","order_id","review_score","review_comment_title","review_comment_message",'
        '"review_creation_date","review_answer_timestamp"\n'
        'r1,o1,5,Ótimo,"Chegou rápido,\nrecomendo",2017-10-11 00:00:00,2017-10-12 10:00:00\n'
        "r2,o2,1,,Produto quebrado,2018-01-21 00:00:00,2018-01-22 10:00:00\n"
        "r3,o3,4,,,2018-02-21 00:00:00,2018-02-22 10:00:00\n"
        "r4,o2,3,,.,2018-01-21 00:00:00,2018-01-22 10:00:00\n"
    ),
    "olist_products_dataset.csv": (
        '"product_id","product_category_name","product_name_lenght","product_description_lenght",'
        '"product_photos_qty","product_weight_g","product_length_cm","product_height_cm","product_width_cm"\n'
        "p1,beleza_saude,40,287,1,225,16,10,14\n"
        "p2,pc_gamer,44,276,1,1000,30,18,20\n"
        "p3,,,,,,,,\n"
    ),
    "olist_sellers_dataset.csv": (
        '"seller_id","seller_zip_code_prefix","seller_city","seller_state"\n'
        '"s1","01037",sao paulo,SP\n'
        '"s2","13844",mogi guacu,SP\n'
    ),
    # The real file starts with a UTF-8 byte order mark.
    "product_category_name_translation.csv": (
        "﻿product_category_name,product_category_name_english\n"
        "beleza_saude,health_beauty\n"
    ),
}


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    d = tmp_path / "raw"
    d.mkdir()
    for name, text in CSVS.items():
        (d / name).write_text(text, encoding="utf-8")
    return d


@pytest.fixture
def warehouse(raw_dir: Path, tmp_path: Path) -> Path:
    from warehouse_agent.warehouse import build_warehouse

    db = tmp_path / "warehouse.duckdb"
    build_warehouse(raw_dir, db)
    return db
