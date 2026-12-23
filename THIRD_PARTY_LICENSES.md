# サードパーティライセンス表記（Third-Party Licenses）

このソフトウェア本体は **GNU Affero General Public License v3.0 (AGPL-3.0)** のもとで公開されています（本文は [LICENSE](LICENSE) を参照してください）。

以下は、本ソフトウェアに同梱している AI モデル、学習データ、利用しているオープンソースライブラリ、およびアセットの権利表記とライセンス一覧です。

---

## 1. 同梱している AI モデル

### `models/mahjong-yolon-best.onnx` (`nikmomo/Mahjong-YOLO`)
- **URL**: https://github.com/nikmomo/Mahjong-YOLO
- **モデル本体（Ultralytics YOLOv11n 由来）のライセンス**: GNU AGPL-3.0 (`https://ultralytics.com/license`)
  - ※ONNX メタデータに `author: Ultralytics`, `license: AGPL-3.0 License (https://ultralytics.com/license)` の記載があります。このため、本ソフトウェア全体も AGPL-3.0 で提供しています。
- **リポジトリ（`nikmomo/Mahjong-YOLO`）のライセンス**: MIT License

```text
MIT License

Copyright (c) 2024 Shin Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. AI モデルの学習データ

### `shinz114514/mahjong-hand-photos-taken-with-mobile-camera`
- **URL**: https://www.kaggle.com/datasets/shinz114514/mahjong-hand-photos-taken-with-mobile-camera
- **ライセンス**: MIT License（Kaggle データセットページのメタデータで確認）
- **内容**: スマートフォンで撮影した実物の日本麻雀牌の写真データ（34種＋赤ドラ対応）。学習データそのものは本リポジトリには含めていません。

---

## 3. 利用しているオープンソースライブラリ

| ライブラリ | バージョン | URL | 著作権者 / 開発元 | ライセンス |
| :--- | :--- | :--- | :--- | :--- |
| `onnxruntime` | 1.32.0 | https://onnxruntime.ai | Microsoft Corporation | MIT License |
| `mahjong` | 2.3.0 | https://github.com/MahjongRepository/mahjong | Alexey Lisikhin | MIT License |
| `opencv-python` | 5.1.0.95 | https://github.com/opencv/opencv-python | OpenCV Team | Apache License 2.0 |
| `mss` | 10.2.0 | https://github.com/BoboTiG/python-mss | Copyright (c) 2013-2026, Mickaël 'Tiger-222' Schoentgen | MIT License |
| `Pillow` | 13.0.0 | https://python-pillow.org | Jeffrey 'Alex' Clark et al. | MIT-CMU License |
| `numpy` | 2.5.5 | https://numpy.org | Travis E. Oliphant et al. | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| `openvr` (`pyopenvr`) | 2.18.401 | https://github.com/cmbruns/pyopenvr | Christopher Bruns and contributors | BSD-3-Clause |
| OpenVR SDK (`libopenvr_api_64.dll` 等、`openvr` 同梱) | `openvr` 2.18.401 同梱 | https://github.com/ValveSoftware/openvr | Valve Corporation | BSD-3-Clause |
| `tkinter` / `ctypes` | Python 3.12 同梱 | https://docs.python.org/ja/3/library/tkinter.html | Python Software Foundation | PSF License |

### `mss` ライセンス全文（MIT License）

```text
MIT License

Copyright (c) 2013-2026, Mickaël 'Tiger-222' Schoentgen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### `openvr`（`pyopenvr`）ライセンス全文（BSD-3-Clause）

```text
Copyright (c) 2016, Christopher Bruns
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation and/or
other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
may be used to endorse or promote products derived from this software without
specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### OpenVR SDK（`libopenvr_api_64.dll` など）ライセンス全文（BSD-3-Clause）

```text
Copyright (c) 2015, Valve Corporation
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation and/or
other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
may be used to endorse or promote products derived from this software without
specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## 4. アセット・テスト用素材

- **`assets/app_icon.ico`**：本プロジェクトのためにプログラムによる幾何学描画で作成したオリジナルアイコンです（外部素材・商用フォント不使用）。
- **ゲームの牌画像・ボタン画像**：本リポジトリには一切含めていません。利用者が各自の環境で登録して使用します。
- **検証時の外部素材**：開発時の表示テストに CC0 1.0 Public Domain の [FluffyStuff/riichi-mahjong-tiles](https://github.com/FluffyStuff/riichi-mahjong-tiles) を一時利用しましたが、本リポジトリおよび配布物には含めていません。
