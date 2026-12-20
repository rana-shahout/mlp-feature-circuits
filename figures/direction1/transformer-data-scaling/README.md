# Data scaling across 30 layers

[All studies](../../README.md)

**SmolLM2-135M on TinyStories** · Completed 2026-12-20 UTC · Five paired replicas · Mean ± sample SD

Each layer predicts the actual next token across 49,152 classes. Five paired fits per setting compare random windows, story openings and matched histories. The full transformer reference uses the same validation targets. TEST stayed sealed.

TEST remains sealed for this study.

- Source run `20261219t202316z-127ad51f-a748-45a6-bc3e-cf2a4a5fd5ab` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/62e73083bfb015f11271281a966d8bb4d7f53dc3) `62e73083bfb015f11271281a966d8bb4d7f53dc3`
- [Configuration `transformer-data-scaling`](https://github.com/rana-shahout/mlp-feature-circuits/blob/62e73083bfb015f11271281a966d8bb4d7f53dc3/configs/framework/transformer-data-scaling.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/62e73083bfb015f11271281a966d8bb4d7f53dc3/src/framework/direction1/scaling/report.py)

### Direct affine advantage across layers

![Direct affine advantage across layers](overview.png)

### Layer 0 · Scaling and optimization

![Layer 0 · Scaling and optimization](layer-00.png)

### Layer 1 · Scaling and optimization

![Layer 1 · Scaling and optimization](layer-01.png)

### Layer 2 · Scaling and optimization

![Layer 2 · Scaling and optimization](layer-02.png)

### Layer 3 · Scaling and optimization

![Layer 3 · Scaling and optimization](layer-03.png)

### Layer 4 · Scaling and optimization

![Layer 4 · Scaling and optimization](layer-04.png)

### Layer 5 · Scaling and optimization

![Layer 5 · Scaling and optimization](layer-05.png)

### Layer 6 · Scaling and optimization

![Layer 6 · Scaling and optimization](layer-06.png)

### Layer 7 · Scaling and optimization

![Layer 7 · Scaling and optimization](layer-07.png)

### Layer 8 · Scaling and optimization

![Layer 8 · Scaling and optimization](layer-08.png)

### Layer 9 · Scaling and optimization

![Layer 9 · Scaling and optimization](layer-09.png)

### Layer 10 · Scaling and optimization

![Layer 10 · Scaling and optimization](layer-10.png)

### Layer 11 · Scaling and optimization

![Layer 11 · Scaling and optimization](layer-11.png)

### Layer 12 · Scaling and optimization

![Layer 12 · Scaling and optimization](layer-12.png)

### Layer 13 · Scaling and optimization

![Layer 13 · Scaling and optimization](layer-13.png)

### Layer 14 · Scaling and optimization

![Layer 14 · Scaling and optimization](layer-14.png)

### Layer 15 · Scaling and optimization

![Layer 15 · Scaling and optimization](layer-15.png)

### Layer 16 · Scaling and optimization

![Layer 16 · Scaling and optimization](layer-16.png)

### Layer 17 · Scaling and optimization

![Layer 17 · Scaling and optimization](layer-17.png)

### Layer 18 · Scaling and optimization

![Layer 18 · Scaling and optimization](layer-18.png)

### Layer 19 · Scaling and optimization

![Layer 19 · Scaling and optimization](layer-19.png)

### Layer 20 · Scaling and optimization

![Layer 20 · Scaling and optimization](layer-20.png)

### Layer 21 · Scaling and optimization

![Layer 21 · Scaling and optimization](layer-21.png)

### Layer 22 · Scaling and optimization

![Layer 22 · Scaling and optimization](layer-22.png)

### Layer 23 · Scaling and optimization

![Layer 23 · Scaling and optimization](layer-23.png)

### Layer 24 · Scaling and optimization

![Layer 24 · Scaling and optimization](layer-24.png)

### Layer 25 · Scaling and optimization

![Layer 25 · Scaling and optimization](layer-25.png)

### Layer 26 · Scaling and optimization

![Layer 26 · Scaling and optimization](layer-26.png)

### Layer 27 · Scaling and optimization

![Layer 27 · Scaling and optimization](layer-27.png)

### Layer 28 · Scaling and optimization

![Layer 28 · Scaling and optimization](layer-28.png)

### Layer 29 · Scaling and optimization

![Layer 29 · Scaling and optimization](layer-29.png)

<!-- managed-research-gallery {"date": "2026-12-20", "images": {"layer-00.png": "8ad656d9a8e18a438084eb5df682534099d23652d0a1baf7d37ab4f9e795a863", "layer-01.png": "4e4a55f4941e640874e736d72e2374deb2e89f3efb0b21f7eaad5aa247e4d1b2", "layer-02.png": "73c2c4daeac8bb8dd1394cf3a51fdf549efedd997a830194fe88542362f905d1", "layer-03.png": "abbbe57b68820efdae8fd4213be1fcdba83ff3c858797f1f548476225086d700", "layer-04.png": "e711199245b68f34e081eb3bdb66528ed2ae3c136d42a66a0679e59b07488b1a", "layer-05.png": "b928d9117b611b6df5d5b5ec9284539a9c0624513a5b52ea5bb4e0e0c61ed218", "layer-06.png": "984214dc2d5da8a0e8a096cb238b3b45becd3b59df3da5484e6ec8a061ede5f6", "layer-07.png": "025cf7fd7de8af8c3436366e88e2d7e091d43a2148485154bcc3a63edd84f07c", "layer-08.png": "b47f93316bfe2b7bd4f46e9bebf2f2171f835182537b814e1bf07e844fae2d74", "layer-09.png": "bf819c65ef45251aff1755b22012bb90c7f213ee627d4b7a7c2d54951423e76b", "layer-10.png": "9477365201af909f6c2da0530350fe755bbcae8d17e4bcd8691c18bc80d789ee", "layer-11.png": "00002703355428167051c37dbaae4aadf2dc8cf8052ee4834bfbd87af4801530", "layer-12.png": "5fee888b6de2bea4ff6b9077840d8e5f061474f2cea327630ecddaca9b4fe128", "layer-13.png": "34faab5ae444d2bb3650a14f7ba5d1b6d68e44004046b6dedb7fca5299ac6a9b", "layer-14.png": "c7ec459407c86bb4b35d469fc2a8fcc88e0dc0440a694a1589497787b475f0bf", "layer-15.png": "87fb64257832840f47ce14f42956bb87a5a3e2728a5a6be755d5c742fa4cd5bb", "layer-16.png": "8b74816978f2b49a335736463fe02a6d1d151d054a145ee5bd5b0c87e561ede1", "layer-17.png": "6fdfbbb273e09de23ba348c5be79ec50d859f29f6cfbb9e1de43151fa4dd3449", "layer-18.png": "1faa6dd7e4fdaedb87d55e53a77e24895532cde91b456e841de3601c190d6829", "layer-19.png": "885000197655b83d659d0350fd5b24910cb34d7668eb20f51ae9478b126030f0", "layer-20.png": "56e590bb08b2d08d149c6b8b822e53a1d90950445ced098375b861200f15844d", "layer-21.png": "233af65b4ba4c3ed0e3bb64634d87ebdcb35413b2004f07f82fc6d9bb2b555fb", "layer-22.png": "1e28ca108309f2d9fd7b76a726e097f43a927db31b88fab40385dd131fb5b0c1", "layer-23.png": "fcbda3ae91459fabddb7c57ea732adfaeb30b22482d29ac5bce4c1071164ca17", "layer-24.png": "609bb677e1658793c64e11ce5a32cba6e6527fcc8aaf94ee034c305883e82714", "layer-25.png": "f28a94fa7934c9e80c739ae1f18acac72f622c7653df0e158594cb931fd39ba3", "layer-26.png": "7c91b3727b66ac46face498ef1b08bb05a656fcdd17605273d7e916cf3bd4408", "layer-27.png": "862161916ea27a0eb648e89de4617f785c4783b7b8d7abeb5f253579ae2fca03", "layer-28.png": "34bb7edeb45d98fa8036f01bbfa65660407a65b343832e93435dcd612502e7db", "layer-29.png": "2f3c5e779fdcc11bb53a196304ed96ab8fc45888ca1f3ba413b8f0e7d5ad95fd", "overview.png": "436b8d2fe8d6d1d644f3a772d34d03df90e40e5bbb34ff8979f212a9c4b17e28"}, "protocol": "transformer-data-scaling", "run": "20261219t202316z-127ad51f-a748-45a6-bc3e-cf2a4a5fd5ab", "sha": "62e73083bfb015f11271281a966d8bb4d7f53dc3"} -->
