# Data dictionary

The warehouse is a DuckDB database built from the public Olist dataset: orders placed on
a Brazilian online marketplace between September 2016 and October 2018. Money is in
Brazilian reals (BRL). Every table name and column below is exactly what SQL should use.

## orders

One row per order (99,441 rows). Primary key: `order_id`.

- `order_id`: order identifier.
- `customer_id`: joins to `customers.customer_id`. Each order has its own `customer_id`;
  use `customers.customer_unique_id` to identify a person across orders.
- `order_status`: one of `delivered`, `shipped`, `canceled`, `unavailable`, `invoiced`,
  `processing`, `created`, `approved`. About 97% of orders are `delivered`.
- `order_purchase_timestamp`: when the customer placed the order. Use this column for
  "when" questions about orders and sales.
- `order_approved_at`: when the payment was approved.
- `order_delivered_carrier_date`: when the seller handed the order to the carrier.
- `order_delivered_customer_date`: when the customer received the order. Null when the
  order was not delivered.
- `order_estimated_delivery_date`: the delivery date promised to the customer at purchase.

## order_items

One row per item in an order (112,650 rows). Primary key: (`order_id`, `order_item_id`).

- `order_id`: joins to `orders.order_id`.
- `order_item_id`: position of the item within the order, starting at 1. An order with
  three items has rows 1, 2 and 3. Quantity is the number of rows, not a column.
- `product_id`: joins to `products.product_id`.
- `seller_id`: joins to `sellers.seller_id`. One order can contain items from several sellers.
- `shipping_limit_date`: deadline for the seller to hand the item to the carrier.
- `price`: item price in BRL, excluding freight.
- `freight_value`: freight charged for this item in BRL. When an order has several
  items, the order's freight is split across them.

## order_payments

One row per payment method used on an order (103,886 rows). Primary key:
(`order_id`, `payment_sequential`).

- `order_id`: joins to `orders.order_id`.
- `payment_sequential`: 1 for the first payment method, 2 for the second, and so on. An
  order paid partly with a voucher and partly by card has two rows.
- `payment_type`: `credit_card`, `boleto` (a Brazilian bank payment slip), `voucher`,
  `debit_card` or `not_defined`.
- `payment_installments`: number of monthly installments chosen (credit cards allow
  several; other methods are usually 1).
- `payment_value`: amount paid with this method in BRL. Summing it per order gives the
  total the customer paid, including freight.

## order_reviews

One row per review (99,224 rows). Customers are asked to review an order after it is
delivered or after the estimated delivery date passes.

- `review_id`: review identifier. It is not unique on its own: a few review ids appear on
  more than one order. Use (`review_id`, `order_id`) as the key.
- `order_id`: joins to `orders.order_id`. 547 orders have more than one review.
- `review_score`: 1 to 5 stars. 5 is the best.
- `review_comment_title`: optional short title, in Portuguese. Usually empty.
- `review_comment_message`: optional free-text comment, in Portuguese. About 43% of
  reviews have a title or a message. The text of these reviews is searchable through the
  review search tool, not through SQL.
- `review_creation_date`: date the review survey was sent to the customer.
- `review_answer_timestamp`: when the customer answered the survey.

## customers

One row per `customer_id` (99,441 rows), which means one row per order.

- `customer_id`: joins to `orders.customer_id`.
- `customer_unique_id`: the actual person. 96,096 distinct values. Count distinct
  `customer_unique_id` to count customers, and group by it to find repeat buyers.
- `customer_zip_code_prefix`: first five digits of the zip code, as text (keeps leading zeros).
- `customer_city`: city name, lowercase, without accents.
- `customer_state`: two-letter Brazilian state code, such as `SP` (São Paulo), `RJ`
  (Rio de Janeiro) or `MG` (Minas Gerais). 27 states.

## sellers

One row per seller (3,095 rows). Primary key: `seller_id`.

- `seller_id`: joins to `order_items.seller_id`.
- `seller_zip_code_prefix`: first five digits of the zip code, as text.
- `seller_city`: city name, lowercase, without accents.
- `seller_state`: two-letter Brazilian state code.

## products

One row per product (32,951 rows). Primary key: `product_id`.

- `product_id`: joins to `order_items.product_id`.
- `product_category_name`: category in Portuguese, such as `beleza_saude`. Null for 610
  products. Join to `category_translation` for the English name.
- `product_name_length`, `product_description_length`: number of characters in the
  listing's name and description. The text itself is not in the dataset.
- `product_photos_qty`: number of photos on the listing.
- `product_weight_g`, `product_length_cm`, `product_height_cm`, `product_width_cm`:
  package weight and dimensions.

## category_translation

Maps Portuguese category names to English (71 rows).

- `product_category_name`: Portuguese name; joins to `products.product_category_name`.
- `product_category_name_english`: English name, such as `health_beauty`.

Two categories used by products have no translation: `pc_gamer` and
`portateis_cozinha_e_preparadores_de_alimentos` (portable kitchen appliances). Use a LEFT
JOIN and fall back to the Portuguese name:
`coalesce(t.product_category_name_english, p.product_category_name)`.

## geolocation

Latitude and longitude for zip code prefixes (1,000,163 rows). There are many rows per
`geolocation_zip_code_prefix`, so aggregate (for example `avg(geolocation_lat)`) before
joining to customers or sellers, or the join will multiply rows.

- `geolocation_zip_code_prefix`: first five digits of a zip code, as text.
- `geolocation_lat`, `geolocation_lng`: coordinates.
- `geolocation_city`, `geolocation_state`: city and state for the coordinates.

## How the tables join

- `orders.customer_id` = `customers.customer_id`
- `order_items.order_id` = `orders.order_id`
- `order_items.product_id` = `products.product_id`
- `order_items.seller_id` = `sellers.seller_id`
- `order_payments.order_id` = `orders.order_id`
- `order_reviews.order_id` = `orders.order_id`
- `products.product_category_name` = `category_translation.product_category_name`

Joining `orders` to both `order_items` and `order_payments` in the same query multiplies
rows (items × payments). Aggregate each one per `order_id` first, then join.
