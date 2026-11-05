"""Testa a interface Flask num navegador headless e salva os prints (sem gravar a tela do usuário).

Uso (com o app rodando em 127.0.0.1:5000): python src/fase4/app/testa_interface.py PASTA_DE_SAIDA ECG_DE_TESTE.jpg
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

saida, upload = Path(sys.argv[1]), sys.argv[2]
saida.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1100, "height": 900})
    pg.goto("http://127.0.0.1:5000/")
    pg.screenshot(path=str(saida / "app_inicio.png"), full_page=True)
    # 1) envio de arquivo pelo formulário
    pg.set_input_files("input[type=file]", upload)
    pg.click("button[type=submit]")
    pg.wait_for_selector(".res")
    print("upload |", pg.inner_text(".res h2"))
    pg.screenshot(path=str(saida / "app_resultado_upload.png"), full_page=True)
    # 2) cada exemplo do conjunto de teste
    links = [a.get_attribute("href") for a in pg.query_selector_all(".ex a")]
    for href in links:
        pg.goto("http://127.0.0.1:5000" + href)
        verdadeiro = pg.inner_text(".res small b") if pg.query_selector(".res small b") else "?"
        print(href.split("/")[-1], "| previsto:", pg.inner_text(".res h2"), "| rótulo:", verdadeiro)
    # 3) erro tratado: arquivo que não é imagem
    falso = saida / "nao_e_imagem.jpg"
    falso.write_text("isto não é uma imagem")
    pg.goto("http://127.0.0.1:5000/")
    pg.set_input_files("input[type=file]", str(falso))
    pg.click("button[type=submit]")
    pg.wait_for_selector(".erro")
    print("erro |", pg.inner_text(".erro"))
    pg.screenshot(path=str(saida / "app_erro.png"))
    falso.unlink()
    b.close()
