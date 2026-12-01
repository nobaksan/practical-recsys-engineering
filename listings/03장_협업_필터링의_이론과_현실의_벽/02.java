// CartClusterUserBasedMartBOImpl.java (핵심 발췌)
if (model.getGender() == 1) {
  setClusterMap("M00", map, model);
} else switch (model.getAge()) {
  case 1 : setClusterMap("F01", map, model); setClusterMap("F02", map, model); break;
  case 2 : setClusterMap("F01", map, model); setClusterMap("F02", map, model); setClusterMap("F03", map, model); break;
  // ... case k -> F(k-1), F(k), F(k+1) 세 버킷에 중복 배정 ...
  case 11: setClusterMap("F10", map, model); setClusterMap("F11", map, model); break;
  default: break;
}
