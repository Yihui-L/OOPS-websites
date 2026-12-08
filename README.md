# OOPS 应用手册与 Target 扫参

[进入 OOPS 手册与 Target 算例](https://yihui-l.github.io/OOPS-websites/)

| 栏目 | 内容 |
| --- | --- |
| [OOPS应用](https://yihui-l.github.io/OOPS-websites/) | DESC与SIMSOPT的lhq/lyh四版本，mapping原理、维护版class参数与谱残差。 |
| [simsopt优化extcur](https://yihui-l.github.io/OOPS-websites/Source-Code/extcur.html) | 第五个vmec.py版本，自由边界EXTCUR参数向量及输入输出。 |
| [算例](https://yihui-l.github.io/OOPS-websites/Target-scan/) | 54组target扫描：OOPS/LCForm × QO/pwO/PS × TO/PO/HO × 三个振幅，三坐标图、参数和原始数组。 |

这些新图是目标场演示，没有新的equilibrium优化结果。五份源码来自OOPS-docs提交`524dbb2`；Source-Code保存实际公开副本、参数表与哈希清单。DESC与SIMSOPT相应数值mapping逐点核验，不替代完整宿主求解器集成测试。谱目标不强制demo B(η)的幅值或排序。

统一网站从`main`分支根目录发布，`.nojekyll`关闭Jekyll处理；Source-Code收纳源码、文档、主题与构建脚本，Target-scan收纳扫描脚本、图像、参数和NPZ数据。

```bash
python Target-scan/generate_targets.py
python Source-Code/tools/build_site.py
python Source-Code/tools/check_site.py
python -m http.server 8000
```

生成图像需要NumPy与Matplotlib；静态网站浏览不依赖私有仓库。预览入口为`http://localhost:8000/`。保留各源码的原有许可与引用；字体许可见`Source-Code/assets/fonts/LICENSES.txt`。
