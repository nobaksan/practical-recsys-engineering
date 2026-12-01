# mes-batch-stats/scripts/purchase/prod/dataforcf.R (핵심 발췌)
dt.purchase[, purchase := 5]
dt.cart[, cart := 2.5]
normalize <- function(v, maxv, minv) {
  return(round((v - minv) / (maxv - minv) * 2.4 + 0.1, digits = 1))
}
dt.search[, search := normalize(search, max(dt.search$search), min(dt.search$search))]
rdt <- merged[, .(userId, productId, rate = purchase + cart + search)]
