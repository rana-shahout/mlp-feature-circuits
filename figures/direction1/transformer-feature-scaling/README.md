# Rank, feature width and transfer

[All studies](../../README.md)

**SmolLM2-135M on TinyStories** · Completed 2026-12-20 UTC · Five paired replicas · Mean ± sample SD

All layers predict the next observed token across 49,152 classes. Screening uses one seed at 100k targets per stage. Confirmation uses five paired seeds at 500k. Error bars show sample SD. Validation uses fresh documents. TEST stayed sealed.

TEST remains sealed for this study.

- Source run `20261220t145500z-bfd497f3-c53d-48cc-bf3f-ff599b474710` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/b95ca90cb74f59abf3636c90be1de1fd73de5d26) `b95ca90cb74f59abf3636c90be1de1fd73de5d26`
- [Configuration `transformer-feature-scaling`](https://github.com/rana-shahout/mlp-feature-circuits/blob/b95ca90cb74f59abf3636c90be1de1fd73de5d26/configs/framework/transformer-feature-scaling.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/b95ca90cb74f59abf3636c90be1de1fd73de5d26/src/framework/direction1/features/report.py)

### Matched comparisons across layers

![Matched comparisons across layers](overview.png)

### Layer 0 · Width and transfer

![Layer 0 · Width and transfer](layer-00.png)

### Layer 1 · Width and transfer

![Layer 1 · Width and transfer](layer-01.png)

### Layer 2 · Width and transfer

![Layer 2 · Width and transfer](layer-02.png)

### Layer 3 · Width and transfer

![Layer 3 · Width and transfer](layer-03.png)

### Layer 4 · Width and transfer

![Layer 4 · Width and transfer](layer-04.png)

### Layer 5 · Width and transfer

![Layer 5 · Width and transfer](layer-05.png)

### Layer 6 · Width and transfer

![Layer 6 · Width and transfer](layer-06.png)

### Layer 7 · Width and transfer

![Layer 7 · Width and transfer](layer-07.png)

### Layer 8 · Width and transfer

![Layer 8 · Width and transfer](layer-08.png)

### Layer 9 · Width and transfer

![Layer 9 · Width and transfer](layer-09.png)

### Layer 10 · Width and transfer

![Layer 10 · Width and transfer](layer-10.png)

### Layer 11 · Width and transfer

![Layer 11 · Width and transfer](layer-11.png)

### Layer 12 · Width and transfer

![Layer 12 · Width and transfer](layer-12.png)

### Layer 13 · Width and transfer

![Layer 13 · Width and transfer](layer-13.png)

### Layer 14 · Width and transfer

![Layer 14 · Width and transfer](layer-14.png)

### Layer 15 · Width and transfer

![Layer 15 · Width and transfer](layer-15.png)

### Layer 16 · Width and transfer

![Layer 16 · Width and transfer](layer-16.png)

### Layer 17 · Width and transfer

![Layer 17 · Width and transfer](layer-17.png)

### Layer 18 · Width and transfer

![Layer 18 · Width and transfer](layer-18.png)

### Layer 19 · Width and transfer

![Layer 19 · Width and transfer](layer-19.png)

### Layer 20 · Width and transfer

![Layer 20 · Width and transfer](layer-20.png)

### Layer 21 · Width and transfer

![Layer 21 · Width and transfer](layer-21.png)

### Layer 22 · Width and transfer

![Layer 22 · Width and transfer](layer-22.png)

### Layer 23 · Width and transfer

![Layer 23 · Width and transfer](layer-23.png)

### Layer 24 · Width and transfer

![Layer 24 · Width and transfer](layer-24.png)

### Layer 25 · Width and transfer

![Layer 25 · Width and transfer](layer-25.png)

### Layer 26 · Width and transfer

![Layer 26 · Width and transfer](layer-26.png)

### Layer 27 · Width and transfer

![Layer 27 · Width and transfer](layer-27.png)

### Layer 28 · Width and transfer

![Layer 28 · Width and transfer](layer-28.png)

### Layer 29 · Width and transfer

![Layer 29 · Width and transfer](layer-29.png)

<!-- managed-research-gallery {"date": "2026-12-20", "images": {"layer-00.png": "f65e639fea9f533574ef8b0002f1e556811d508121247a969ae4c7aef181168a", "layer-01.png": "1ffacac42bcf36b6357c3d44741924c39dcdaf4f96375e79b83f55ee01e980eb", "layer-02.png": "9308e8f0fd0fbba946fc88fef70400603d1ed5565df1d1a8520b492ba04dfb0b", "layer-03.png": "5ba529b396fcb3b2fa0016c089a479ea5c325aec07ca0678ea923d36e48890c1", "layer-04.png": "4d31cd482839fa56883f64d4a513f110b99ff9b55d17d114d55096c5ef644997", "layer-05.png": "7534d165e3b992d44f3614e748272f00dd7469d79e118fa45debe00ef19ac7a7", "layer-06.png": "aa37bcea6d65bea641cd7581e4760f066cf53d1d5a032ac27d26b7d5ec76b96e", "layer-07.png": "76eec2d2a59d897fc87abcc9e9dd6d37a1a8cc174a43e447f9600e650bea4658", "layer-08.png": "902aafa9bb1e275409bd9ebdcfb953548c9c3be325115264b37338e4c54eb636", "layer-09.png": "47c5fbf355e769ad829bdc19fbc601f5299cc2c8b335be1fe19dca80673013da", "layer-10.png": "fb9f485166ea4d533ce213da2136dee3b22633a338e552136ce84f36d5fec259", "layer-11.png": "cfe499d70879892ae0e0d13bbfeb8318ffbf562f2f0903fc0f102a7151e44889", "layer-12.png": "83d4bfa31f2cf51016feb3355f2960c0e3b270e8ef2a33e483bfdab222bbe5f8", "layer-13.png": "15cf1ba66a6940a2dd74933ed1a34a961352ef5b271026e036069a1d3c0ad524", "layer-14.png": "1d9bd5552ba32658187e46d6585ee7065d8cf59b1d9117d186c1ad6c06ccd8a6", "layer-15.png": "0442b08c2709fb1a2c7cc46a4b4e44a5dcdf4bc771b75c6f526683a7fe394758", "layer-16.png": "0028d9eef34439a9151dee1e481b98f8380969f27cc15279ced4874d439cc018", "layer-17.png": "dd914b2c8f5b3d96baf856a61d7b669537237f9f98b6822c04c228142a8e9813", "layer-18.png": "dbdcff366b9e4943ad4fd5b276c790c119b3e20b8010a24f14d34968a4977188", "layer-19.png": "6d4f4824ee3e52be8be424e9a82c8248bf72728e4db12a920d84140c0b4b85f1", "layer-20.png": "6690885fd53479ad890ba357868e24c24f51fe893be86e23e6a54d5150b73007", "layer-21.png": "09728a300994bfdca05a7f3f222bce06d2eff8a18414dbce2d5bdef32bea1c04", "layer-22.png": "012a9a27be766b07d6237d709c34402562afd06c049a0daa4bfcb400971459f7", "layer-23.png": "3e2a3dd803358b1ed3f616c5f7f6a077349effb1989899d90730e111772cc504", "layer-24.png": "38b7dfd577bf0916abe071fee6d891f8acb99d97c162d449465bae3ecc74a4ff", "layer-25.png": "a7cbb7ec1ffbad33b3964810170cf4cb18d47a85fda0937ab728f54832c957cf", "layer-26.png": "33c4e56ca731cf9038cce97989ebaeaadf6db21143f16e9af383594eff46e900", "layer-27.png": "29bb2a6a6fa781c250edf3f74630bb8bd34fd72e6f6cefc58acfe2fbd102507b", "layer-28.png": "24f4ce623e6d95f1efcf20fb9bb77d259c6b4a38ecf48751427bf80ac1d03393", "layer-29.png": "cb0b85a6d08cd65bc058745e6ecd6851bc49976fb7aabdcedb16db39d8af570f", "overview.png": "56ef85c61f59c0cf79fedd5cdb8f050e9b86d39d11a06322d03f51fa0afd72a3"}, "protocol": "transformer-feature-scaling", "run": "20261220t145500z-bfd497f3-c53d-48cc-bf3f-ff599b474710", "sha": "b95ca90cb74f59abf3636c90be1de1fd73de5d26"} -->
