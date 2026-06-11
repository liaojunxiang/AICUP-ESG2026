"""
ESG PDF 下載與頁面截取
======================
執行前安裝套件：
    pip install requests pypdf pandas tqdm

流程：
  Step 1 - 自動嘗試下載 49 份 PDF 到 output/_cache/
  Step 2 - 印出待手動補檔清單，請把 PDF 手動放入 output/_cache/ 並改成對應檔名
  Step 3 - 為每個 id 產生 {id}_full.pdf 與 {id}_pages.pdf
  Step 4 - 輸出 result.csv

手動補檔方式：
  執行後看「待補檔清單」，把對應的 PDF 下載後，
  放到 output/_cache/ 資料夾，並將檔名改成清單中的「快取檔名」，
  然後重新執行此腳本（已快取的會自動跳過，不會重複下載）。
"""

import json, shutil, time, requests
import pandas as pd
from pathlib import Path
from pypdf import PdfReader, PdfWriter
from tqdm import tqdm

# ── 路徑設定 ─────────────────────────────────────────────────────────────────
CACHE_DIR = Path("output2000/_cache")
FULL_DIR  = Path("output2000/full_pdfs")
PAGE_DIR  = Path("output2000/page_pdfs")
OUTPUT_CSV = Path("output2000/result.csv")

for d in [CACHE_DIR, FULL_DIR, PAGE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── 資料 ─────────────────────────────────────────────────────────────────────
URL_DATA = [
  {
    "url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf",
    "cache_filename": "82d122807689ea8903b1af8755b3b6cc.pdf",
    "id_count": 26,
    "ids": [
      11002,
      11044,
      11056,
      11081,
      11089,
      11118,
      11126,
      11195,
      11206,
      11229,
      11315,
      11343,
      11650,
      11686,
      11731,
      11778,
      11803,
      11842,
      11879,
      11883,
      11890,
      11903,
      11915,
      11948,
      11991,
      11992
    ]
  },
  {
    "url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf",
    "cache_filename": "f7b0172e4bd69eacce0ee884cb4efb8b.pdf",
    "id_count": 23,
    "ids": [
      11168,
      11211,
      11238,
      11241,
      11247,
      11249,
      11266,
      11300,
      11450,
      11470,
      11550,
      11591,
      11634,
      11637,
      11698,
      11741,
      11770,
      11894,
      11914,
      11929,
      11965,
      11971,
      11975
    ]
  },
  {
    "url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html",
    "cache_filename": "11eb036ac7b31a55221cdac70e2f4d9a.pdf",
    "id_count": 13,
    "ids": [
      11042,
      11090,
      11142,
      11199,
      11289,
      11367,
      11427,
      11568,
      11630,
      11641,
      11713,
      11748,
      11988
    ]
  },
  {
    "url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf",
    "cache_filename": "64beb3e88b5849ec3ddcb9316ac240e3.pdf",
    "id_count": 19,
    "ids": [
      11147,
      11202,
      11246,
      11251,
      11281,
      11306,
      11316,
      11369,
      11407,
      11442,
      11495,
      11545,
      11560,
      11635,
      11725,
      11751,
      11789,
      11858,
      11919
    ]
  },
  {
    "url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf",
    "cache_filename": "af27dac4c71717980b1e569cd5545df0.pdf",
    "id_count": 20,
    "ids": [
      11024,
      11030,
      11098,
      11204,
      11236,
      11255,
      11296,
      11322,
      11363,
      11374,
      11390,
      11498,
      11509,
      11607,
      11821,
      11828,
      11880,
      11911,
      11969,
      11986
    ]
  },
  {
    "url": "https://esg.deltaww.com/CSR-Reports",
    "cache_filename": "d0037948ca9f07f08ac7aa0306f4c65f.pdf",
    "id_count": 25,
    "ids": [
      11009,
      11076,
      11116,
      11187,
      11355,
      11368,
      11400,
      11493,
      11519,
      11521,
      11621,
      11628,
      11761,
      11779,
      11795,
      11797,
      11804,
      11808,
      11816,
      11833,
      11931,
      11936,
      11943,
      11985,
      11990
    ]
  },
  {
    "url": "https://esg.fubonlife.com.tw/esg-report",
    "cache_filename": "fa09db214fe2a1567a766eb653201607.pdf",
    "id_count": 45,
    "ids": [
      11035,
      11129,
      11136,
      11158,
      11163,
      11171,
      11186,
      11235,
      11243,
      11245,
      11272,
      11278,
      11279,
      11305,
      11311,
      11348,
      11352,
      11396,
      11401,
      11426,
      11449,
      11452,
      11474,
      11527,
      11574,
      11577,
      11584,
      11616,
      11688,
      11692,
      11742,
      11758,
      11794,
      11819,
      11827,
      11848,
      11865,
      11867,
      11889,
      11902,
      11908,
      11913,
      11921,
      11923,
      11993
    ]
  },
  {
    "url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf",
    "cache_filename": "0b62bd5014d3d600cca7bf344e9779f6.pdf",
    "id_count": 20,
    "ids": [
      11038,
      11103,
      11128,
      11143,
      11203,
      11213,
      11282,
      11293,
      11411,
      11425,
      11482,
      11489,
      11490,
      11542,
      11555,
      11587,
      11643,
      11740,
      11760,
      11787
    ]
  },
  {
    "url": "https://esg.novatek.com.tw/upload/media/ESG-Report/2024/2024-ESG-Report.pdf",
    "cache_filename": "9ab5a72045bebb88fa534ced915c6fb8.pdf",
    "id_count": 4,
    "ids": [
      11248,
      11376,
      11694,
      11900
    ]
  },
  {
    "url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf",
    "cache_filename": "e6112f0119cf2b6176683a5e5d7a2a28.pdf",
    "id_count": 18,
    "ids": [
      11021,
      11058,
      11099,
      11104,
      11113,
      11122,
      11124,
      11130,
      11162,
      11280,
      11468,
      11501,
      11517,
      11663,
      11678,
      11707,
      11744,
      11967
    ]
  },
  {
    "url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf",
    "cache_filename": "7a2a78ad958a39d032645377587cd35f.pdf",
    "id_count": 46,
    "ids": [
      11005,
      11007,
      11049,
      11062,
      11088,
      11107,
      11131,
      11146,
      11148,
      11183,
      11200,
      11207,
      11214,
      11228,
      11257,
      11277,
      11302,
      11331,
      11358,
      11377,
      11399,
      11475,
      11508,
      11547,
      11552,
      11610,
      11627,
      11636,
      11647,
      11680,
      11681,
      11682,
      11711,
      11722,
      11743,
      11771,
      11772,
      11805,
      11832,
      11840,
      11905,
      11920,
      11924,
      11932,
      11950,
      11973
    ]
  },
  {
    "url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder",
    "cache_filename": "f7999456cb01e05fa6929588debb8256.pdf",
    "id_count": 25,
    "ids": [
      11027,
      11215,
      11265,
      11276,
      11303,
      11328,
      11332,
      11356,
      11432,
      11434,
      11507,
      11526,
      11530,
      11580,
      11721,
      11750,
      11764,
      11767,
      11784,
      11863,
      11873,
      11899,
      11906,
      11916,
      11989
    ]
  },
  {
    "url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf",
    "cache_filename": "6698cab57c7cdc3eeee9f3e671323ae4.pdf",
    "id_count": 18,
    "ids": [
      11040,
      11091,
      11154,
      11157,
      11166,
      11240,
      11334,
      11336,
      11388,
      11392,
      11435,
      11500,
      11544,
      11598,
      11600,
      11664,
      11854,
      11925
    ]
  },
  {
    "url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf",
    "cache_filename": "f9a773ee698b9db42755ea6adf32d71e.pdf",
    "id_count": 44,
    "ids": [
      11019,
      11068,
      11114,
      11134,
      11149,
      11153,
      11172,
      11188,
      11196,
      11197,
      11219,
      11242,
      11244,
      11294,
      11304,
      11319,
      11349,
      11354,
      11360,
      11370,
      11393,
      11412,
      11413,
      11448,
      11512,
      11513,
      11596,
      11626,
      11631,
      11654,
      11677,
      11685,
      11687,
      11690,
      11696,
      11715,
      11737,
      11777,
      11904,
      11918,
      11938,
      11959,
      11962,
      11994
    ]
  },
  {
    "url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf",
    "cache_filename": "321ee97111911e91cac8e7d22ac27a47.pdf",
    "id_count": 20,
    "ids": [
      11011,
      11031,
      11034,
      11176,
      11283,
      11286,
      11291,
      11480,
      11645,
      11708,
      11719,
      11774,
      11834,
      11868,
      11876,
      11927,
      11935,
      11960,
      11972,
      11977
    ]
  },
  {
    "url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf",
    "cache_filename": "cf663e9a1233eb86c32b9d3aacb126f2.pdf",
    "id_count": 13,
    "ids": [
      11073,
      11077,
      11135,
      11175,
      11210,
      11428,
      11662,
      11734,
      11754,
      11798,
      11844,
      11869,
      11956
    ]
  },
  {
    "url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf",
    "cache_filename": "aed154c4e8b6eae37951a6e78701c025.pdf",
    "id_count": 21,
    "ids": [
      11025,
      11259,
      11262,
      11284,
      11338,
      11439,
      11457,
      11466,
      11492,
      11503,
      11515,
      11524,
      11572,
      11668,
      11691,
      11781,
      11810,
      11851,
      11878,
      11998,
      12000
    ]
  },
  {
    "url": "https://media-ctbc.todayir.com/pdf/esg_report/2024/2024_Sustainability_Report_CN.pdf",
    "cache_filename": "14f2a601ed9344445ba0cf16ee9dc986.pdf",
    "id_count": 5,
    "ids": [
      11061,
      11159,
      11379,
      11549,
      11812
    ]
  },
  {
    "url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf",
    "cache_filename": "eb13925386563f500942053957842ddb.pdf",
    "id_count": 26,
    "ids": [
      11029,
      11039,
      11059,
      11083,
      11111,
      11120,
      11264,
      11314,
      11402,
      11406,
      11471,
      11472,
      11488,
      11528,
      11567,
      11606,
      11670,
      11726,
      11735,
      11747,
      11766,
      11800,
      11813,
      11815,
      11901,
      11958
    ]
  },
  {
    "url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf",
    "cache_filename": "f4934712199931226fb6f094baa6720a.pdf",
    "id_count": 17,
    "ids": [
      11028,
      11033,
      11046,
      11160,
      11170,
      11181,
      11190,
      11285,
      11310,
      11382,
      11421,
      11438,
      11559,
      11605,
      11638,
      11893,
      11968
    ]
  },
  {
    "url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf",
    "cache_filename": "970c17a34ff943f10f5f0892e3687b9f.pdf",
    "id_count": 26,
    "ids": [
      11003,
      11048,
      11080,
      11087,
      11141,
      11173,
      11261,
      11268,
      11271,
      11290,
      11469,
      11487,
      11491,
      11520,
      11537,
      11564,
      11644,
      11673,
      11802,
      11809,
      11818,
      11820,
      11861,
      11875,
      11881,
      11961
    ]
  },
  {
    "url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf",
    "cache_filename": "d09700a4b6c678e7a340b05f01affecf.pdf",
    "id_count": 17,
    "ids": [
      11052,
      11117,
      11140,
      11225,
      11233,
      11299,
      11323,
      11335,
      11344,
      11563,
      11625,
      11756,
      11786,
      11814,
      11897,
      11909,
      11939
    ]
  },
  {
    "url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf",
    "cache_filename": "484112abf05b8cf995226ea8c10d6738.pdf",
    "id_count": 31,
    "ids": [
      11018,
      11092,
      11179,
      11221,
      11325,
      11389,
      11409,
      11461,
      11536,
      11558,
      11579,
      11599,
      11629,
      11649,
      11675,
      11723,
      11729,
      11762,
      11830,
      11836,
      11857,
      11859,
      11872,
      11874,
      11886,
      11888,
      11910,
      11942,
      11978,
      11979,
      11980
    ]
  },
  {
    "url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001",
    "cache_filename": "04a1294376eaa3bbde5cf34cc7b2f57e.pdf",
    "id_count": 13,
    "ids": [
      11067,
      11105,
      11108,
      11275,
      11317,
      11329,
      11458,
      11592,
      11642,
      11652,
      11780,
      11987,
      11995
    ]
  },
  {
    "url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw",
    "cache_filename": "688791c1e84d4af5ceec317583e72063.pdf",
    "id_count": 19,
    "ids": [
      11055,
      11084,
      11106,
      11121,
      11220,
      11234,
      11301,
      11408,
      11420,
      11443,
      11553,
      11576,
      11614,
      11672,
      11683,
      11699,
      11749,
      11788,
      11850
    ]
  },
  {
    "url": "https://www.chaileaseholding.com/CSR/ReportDownload",
    "cache_filename": "8695a1ca810a3747b2e4c214ffd91366.pdf",
    "id_count": 17,
    "ids": [
      11015,
      11016,
      11095,
      11110,
      11184,
      11267,
      11394,
      11416,
      11481,
      11597,
      11646,
      11653,
      11843,
      11945,
      11953,
      11964,
      11982
    ]
  },
  {
    "url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw",
    "cache_filename": "d6b3522eac8c8f7c6b91fed9c773ca5c.pdf",
    "id_count": 21,
    "ids": [
      11012,
      11014,
      11045,
      11097,
      11127,
      11132,
      11150,
      11174,
      11194,
      11269,
      11345,
      11395,
      11444,
      11585,
      11590,
      11697,
      11706,
      11755,
      11937,
      11944,
      11984
    ]
  },
  {
    "url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf",
    "cache_filename": "cd5c0820108a316265d7aa52817a18d1.pdf",
    "id_count": 18,
    "ids": [
      11065,
      11079,
      11167,
      11212,
      11365,
      11424,
      11485,
      11541,
      11578,
      11595,
      11624,
      11763,
      11782,
      11792,
      11799,
      11856,
      11887,
      11981
    ]
  },
  {
    "url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf",
    "cache_filename": "b598065e78eb564d60da5d963159b663.pdf",
    "id_count": 17,
    "ids": [
      11050,
      11074,
      11252,
      11312,
      11405,
      11502,
      11504,
      11554,
      11575,
      11639,
      11657,
      11674,
      11773,
      11849,
      11891,
      11934,
      11947
    ]
  },
  {
    "url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf",
    "cache_filename": "775e624967c4dee255d97c7dfda457f8.pdf",
    "id_count": 20,
    "ids": [
      11069,
      11125,
      11185,
      11339,
      11362,
      11419,
      11529,
      11594,
      11601,
      11633,
      11684,
      11716,
      11728,
      11732,
      11791,
      11824,
      11852,
      11917,
      11922,
      11928
    ]
  },
  {
    "url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf",
    "cache_filename": "995339c7c54137aadfd22a2c2e0e0be5.pdf",
    "id_count": 17,
    "ids": [
      11064,
      11226,
      11256,
      11288,
      11292,
      11297,
      11308,
      11318,
      11337,
      11361,
      11422,
      11478,
      11604,
      11623,
      11753,
      11841,
      11941
    ]
  },
  {
    "url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf",
    "cache_filename": "28310d0d76d7c26a1848e4e5d4a936a1.pdf",
    "id_count": 21,
    "ids": [
      11008,
      11047,
      11053,
      11086,
      11138,
      11155,
      11180,
      11222,
      11231,
      11254,
      11270,
      11330,
      11350,
      11359,
      11375,
      11436,
      11453,
      11522,
      11676,
      11730,
      11806
    ]
  },
  {
    "url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf",
    "cache_filename": "95fc9308b71a80d30fb49bb6a2a11a5f.pdf",
    "id_count": 19,
    "ids": [
      11010,
      11022,
      11054,
      11070,
      11109,
      11161,
      11189,
      11198,
      11321,
      11431,
      11440,
      11454,
      11463,
      11523,
      11665,
      11769,
      11775,
      11826,
      11997
    ]
  },
  {
    "url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf",
    "cache_filename": "62905397885fdbcbe2d4da7b332a6896.pdf",
    "id_count": 18,
    "ids": [
      11020,
      11043,
      11102,
      11216,
      11307,
      11333,
      11371,
      11483,
      11535,
      11539,
      11543,
      11651,
      11776,
      11807,
      11811,
      11845,
      11954,
      11970
    ]
  },
  {
    "url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf",
    "cache_filename": "e323a8e0eaa5c10e66fbcab781f4f089.pdf",
    "id_count": 27,
    "ids": [
      11013,
      11041,
      11060,
      11082,
      11096,
      11101,
      11217,
      11227,
      11295,
      11346,
      11384,
      11391,
      11464,
      11476,
      11497,
      11533,
      11571,
      11593,
      11617,
      11618,
      11695,
      11701,
      11718,
      11724,
      11855,
      11864,
      11933
    ]
  },
  {
    "url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note=",
    "cache_filename": "d9c0f87e5e74784ec7b3f4ed99c1fd6a.pdf",
    "id_count": 17,
    "ids": [
      11006,
      11037,
      11078,
      11237,
      11239,
      11429,
      11516,
      11532,
      11615,
      11660,
      11733,
      11745,
      11796,
      11839,
      11853,
      11898,
      11912
    ]
  },
  {
    "url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf",
    "cache_filename": "33a4855555cfb0e396d9c9c6605dc971.pdf",
    "id_count": 25,
    "ids": [
      11001,
      11072,
      11075,
      11085,
      11205,
      11232,
      11258,
      11287,
      11313,
      11320,
      11366,
      11386,
      11460,
      11477,
      11540,
      11603,
      11658,
      11667,
      11710,
      11720,
      11736,
      11823,
      11871,
      11940,
      11949
    ]
  },
  {
    "url": "https://www.nanya.com/ESG/storage/file/e3e8387b-3a38-4f10-b520-779f221bf0e9?v=1774280210",
    "cache_filename": "0f690691f8ee123ccde31984d298676e.pdf",
    "id_count": 5,
    "ids": [
      11218,
      11404,
      11702,
      11884,
      11907
    ]
  },
  {
    "url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf",
    "cache_filename": "19e1aae7ea8ad1bf87799abb621b5329.pdf",
    "id_count": 15,
    "ids": [
      11051,
      11169,
      11253,
      11298,
      11357,
      11423,
      11566,
      11586,
      11620,
      11661,
      11671,
      11705,
      11759,
      11768,
      11926
    ]
  },
  {
    "url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf",
    "cache_filename": "d9988cf379a9c142e295e47f24f536ba.pdf",
    "id_count": 13,
    "ids": [
      11112,
      11133,
      11152,
      11193,
      11274,
      11353,
      11418,
      11506,
      11514,
      11538,
      11611,
      11746,
      11793
    ]
  },
  {
    "url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf",
    "cache_filename": "bd29a1d03cc9940f4b001a88008c6bf2.pdf",
    "id_count": 28,
    "ids": [
      11004,
      11094,
      11144,
      11145,
      11178,
      11260,
      11347,
      11372,
      11403,
      11445,
      11446,
      11456,
      11496,
      11505,
      11531,
      11588,
      11589,
      11609,
      11703,
      11738,
      11739,
      11862,
      11877,
      11895,
      11930,
      11955,
      11957,
      11983
    ]
  },
  {
    "url": "https://www.realtek.com/images/csr/2024.pdf",
    "cache_filename": "506e7f43250b4392a4f168f336413338.pdf",
    "id_count": 18,
    "ids": [
      11036,
      11066,
      11100,
      11156,
      11250,
      11351,
      11387,
      11479,
      11499,
      11556,
      11573,
      11612,
      11640,
      11689,
      11704,
      11882,
      11963,
      11999
    ]
  },
  {
    "url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf",
    "cache_filename": "8606bc8da4e72cc1f5005c7b0160b4ca.pdf",
    "id_count": 20,
    "ids": [
      11093,
      11123,
      11137,
      11164,
      11165,
      11192,
      11201,
      11224,
      11383,
      11430,
      11459,
      11486,
      11494,
      11510,
      11546,
      11569,
      11648,
      11679,
      11785,
      11822
    ]
  },
  {
    "url": "https://www.sinopac.com/esg/files/tw/2024/2024CSR.pdf",
    "cache_filename": "645a6e3bf1bb88c26424ec7a09268af3.pdf",
    "id_count": 2,
    "ids": [
      11534,
      11656
    ]
  },
  {
    "url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf",
    "cache_filename": "8340407b307efe3734c5b5744e258de6.pdf",
    "id_count": 25,
    "ids": [
      11023,
      11071,
      11151,
      11182,
      11209,
      11223,
      11230,
      11273,
      11397,
      11398,
      11415,
      11417,
      11467,
      11473,
      11551,
      11561,
      11581,
      11582,
      11632,
      11669,
      11717,
      11727,
      11752,
      11757,
      11829
    ]
  },
  {
    "url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf",
    "cache_filename": "83d39ffa64c5a92d3c5d7a6130d1189e.pdf",
    "id_count": 38,
    "ids": [
      11057,
      11119,
      11177,
      11208,
      11324,
      11326,
      11327,
      11340,
      11381,
      11385,
      11437,
      11441,
      11447,
      11451,
      11465,
      11525,
      11557,
      11562,
      11565,
      11570,
      11608,
      11613,
      11622,
      11655,
      11659,
      11666,
      11693,
      11709,
      11765,
      11783,
      11801,
      11825,
      11831,
      11846,
      11866,
      11885,
      11951,
      11976
    ]
  },
  {
    "url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download",
    "cache_filename": "2e7d16d0594fc4de49e420ec776ddb8d.pdf",
    "id_count": 20,
    "ids": [
      11017,
      11032,
      11063,
      11139,
      11191,
      11309,
      11341,
      11342,
      11414,
      11433,
      11511,
      11602,
      11714,
      11835,
      11870,
      11896,
      11946,
      11952,
      11966,
      11974
    ]
  },
  {
    "url": "https://www.yuanta.com/Files/TCFDReport/2024/TW/2024TCFD_Report_TC.pdf",
    "cache_filename": "130a5a62913122cfeed6df6e06b55c5b.pdf",
    "id_count": 9,
    "ids": [
      11026,
      11373,
      11462,
      11484,
      11583,
      11838,
      11847,
      11860,
      11996
    ]
  },
  {
    "url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf",
    "cache_filename": "18d68cbef17738b58e8cf1aa0a1b832c.pdf",
    "id_count": 16,
    "ids": [
      11115,
      11263,
      11364,
      11378,
      11380,
      11410,
      11455,
      11518,
      11548,
      11619,
      11700,
      11712,
      11790,
      11817,
      11837,
      11892
    ]
  }
]

DF_RECORDS = [{"id": 11001, "page_number": 109, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11002, "page_number": 219, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11003, "page_number": 58, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11004, "page_number": 47, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11005, "page_number": 126, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11006, "page_number": 74, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11007, "page_number": 94, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11008, "page_number": 121, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11009, "page_number": 54, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11010, "page_number": 98, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11011, "page_number": 151, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11012, "page_number": 101, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11013, "page_number": 13, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11014, "page_number": 73, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11015, "page_number": 76, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11016, "page_number": 125, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11017, "page_number": 144, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11018, "page_number": 217, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11019, "page_number": 180, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11020, "page_number": 111, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11021, "page_number": 69, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11022, "page_number": 9, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11023, "page_number": 175, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11024, "page_number": 89, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11025, "page_number": 36, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11026, "page_number": 21, "pdf_url": "https://www.yuanta.com/Files/TCFDReport/2024/TW/2024TCFD_Report_TC.pdf"}, {"id": 11027, "page_number": 241, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11028, "page_number": 38, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11029, "page_number": 61, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11030, "page_number": 10, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11031, "page_number": 168, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11032, "page_number": 53, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11033, "page_number": 65, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11034, "page_number": 76, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11035, "page_number": 93, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11036, "page_number": 8, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11037, "page_number": 60, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11038, "page_number": 74, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11039, "page_number": 58, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11040, "page_number": 16, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11041, "page_number": 56, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11042, "page_number": 104, "pdf_url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html"}, {"id": 11043, "page_number": 92, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11044, "page_number": 180, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11045, "page_number": 53, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11046, "page_number": 25, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11047, "page_number": 31, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11048, "page_number": 147, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11049, "page_number": 121, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11050, "page_number": 10, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11051, "page_number": 36, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11052, "page_number": 23, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11053, "page_number": 151, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11054, "page_number": 42, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11055, "page_number": 71, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11056, "page_number": 4, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11057, "page_number": 59, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11058, "page_number": 30, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11059, "page_number": 155, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11060, "page_number": 6, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11061, "page_number": 5, "pdf_url": "https://media-ctbc.todayir.com/pdf/esg_report/2024/2024_Sustainability_Report_CN.pdf"}, {"id": 11062, "page_number": 18, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11063, "page_number": 130, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11064, "page_number": 22, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11065, "page_number": 68, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11066, "page_number": 152, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11067, "page_number": 86, "pdf_url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001"}, {"id": 11068, "page_number": 11, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11069, "page_number": 59, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11070, "page_number": 132, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11071, "page_number": 107, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11072, "page_number": 32, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11073, "page_number": 29, "pdf_url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf"}, {"id": 11074, "page_number": 19, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11075, "page_number": 114, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11076, "page_number": 147, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11077, "page_number": 58, "pdf_url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf"}, {"id": 11078, "page_number": 83, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11079, "page_number": 30, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11080, "page_number": 13, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11081, "page_number": 215, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11082, "page_number": 34, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11083, "page_number": 37, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11084, "page_number": 140, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11085, "page_number": 31, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11086, "page_number": 151, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11087, "page_number": 86, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11088, "page_number": 85, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11089, "page_number": 33, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11090, "page_number": 24, "pdf_url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html"}, {"id": 11091, "page_number": 5, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11092, "page_number": 124, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11093, "page_number": 92, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11094, "page_number": 116, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11095, "page_number": 82, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11096, "page_number": 50, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11097, "page_number": 74, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11098, "page_number": 7, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11099, "page_number": 65, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11100, "page_number": 7, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11101, "page_number": 109, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11102, "page_number": 79, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11103, "page_number": 174, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11104, "page_number": 175, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11105, "page_number": 48, "pdf_url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001"}, {"id": 11106, "page_number": 20, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11107, "page_number": 6, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11108, "page_number": 49, "pdf_url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001"}, {"id": 11109, "page_number": 109, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11110, "page_number": 41, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11111, "page_number": 4, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11112, "page_number": 91, "pdf_url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf"}, {"id": 11113, "page_number": 51, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11114, "page_number": 144, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11115, "page_number": 78, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11116, "page_number": 204, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11117, "page_number": 15, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11118, "page_number": 31, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11119, "page_number": 90, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11120, "page_number": 31, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11121, "page_number": 63, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11122, "page_number": 56, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11123, "page_number": 60, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11124, "page_number": 31, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11125, "page_number": 93, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11126, "page_number": 111, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11127, "page_number": 60, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11128, "page_number": 28, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11129, "page_number": 34, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11130, "page_number": 46, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11131, "page_number": 61, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11132, "page_number": 30, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11133, "page_number": 76, "pdf_url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf"}, {"id": 11134, "page_number": 16, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11135, "page_number": 26, "pdf_url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf"}, {"id": 11136, "page_number": 125, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11137, "page_number": 124, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11138, "page_number": 107, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11139, "page_number": 61, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11140, "page_number": 55, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11141, "page_number": 76, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11142, "page_number": 71, "pdf_url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html"}, {"id": 11143, "page_number": 57, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11144, "page_number": 16, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11145, "page_number": 66, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11146, "page_number": 9, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11147, "page_number": 36, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11148, "page_number": 168, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11149, "page_number": 207, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11150, "page_number": 135, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11151, "page_number": 157, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11152, "page_number": 43, "pdf_url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf"}, {"id": 11153, "page_number": 71, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11154, "page_number": 53, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11155, "page_number": 78, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11156, "page_number": 169, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11157, "page_number": 76, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11158, "page_number": 120, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11159, "page_number": 20, "pdf_url": "https://media-ctbc.todayir.com/pdf/esg_report/2024/2024_Sustainability_Report_CN.pdf"}, {"id": 11160, "page_number": 93, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11161, "page_number": 111, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11162, "page_number": 49, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11163, "page_number": 117, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11164, "page_number": 62, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11165, "page_number": 103, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11166, "page_number": 28, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11167, "page_number": 58, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11168, "page_number": 158, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11169, "page_number": 49, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11170, "page_number": 35, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11171, "page_number": 45, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11172, "page_number": 201, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11173, "page_number": 80, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11174, "page_number": 53, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11175, "page_number": 81, "pdf_url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf"}, {"id": 11176, "page_number": 42, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11177, "page_number": 67, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11178, "page_number": 42, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11179, "page_number": 158, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11180, "page_number": 33, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11181, "page_number": 52, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11182, "page_number": 57, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11183, "page_number": 70, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11184, "page_number": 125, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11185, "page_number": 110, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11186, "page_number": 71, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11187, "page_number": 92, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11188, "page_number": 136, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11189, "page_number": 5, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11190, "page_number": 51, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11191, "page_number": 121, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11192, "page_number": 33, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11193, "page_number": 50, "pdf_url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf"}, {"id": 11194, "page_number": 49, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11195, "page_number": 240, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11196, "page_number": 215, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11197, "page_number": 232, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11198, "page_number": 101, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11199, "page_number": 118, "pdf_url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html"}, {"id": 11200, "page_number": 135, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11201, "page_number": 132, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11202, "page_number": 120, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11203, "page_number": 25, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11204, "page_number": 93, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11205, "page_number": 57, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11206, "page_number": 47, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11207, "page_number": 54, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11208, "page_number": 31, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11209, "page_number": 40, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11210, "page_number": 109, "pdf_url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf"}, {"id": 11211, "page_number": 31, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11212, "page_number": 24, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11213, "page_number": 18, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11214, "page_number": 22, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11215, "page_number": 152, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11216, "page_number": 31, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11217, "page_number": 105, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11218, "page_number": 8, "pdf_url": "https://www.nanya.com/ESG/storage/file/e3e8387b-3a38-4f10-b520-779f221bf0e9?v=1774280210"}, {"id": 11219, "page_number": 243, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11220, "page_number": 58, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11221, "page_number": 184, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11222, "page_number": 92, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11223, "page_number": 30, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11224, "page_number": 17, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11225, "page_number": 57, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11226, "page_number": 80, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11227, "page_number": 44, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11228, "page_number": 153, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11229, "page_number": 217, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11230, "page_number": 83, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11231, "page_number": 3, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11232, "page_number": 43, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11233, "page_number": 15, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11234, "page_number": 193, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11235, "page_number": 148, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11236, "page_number": 74, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11237, "page_number": 47, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11238, "page_number": 128, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11239, "page_number": 59, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11240, "page_number": 45, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11241, "page_number": 97, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11242, "page_number": 125, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11243, "page_number": 75, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11244, "page_number": 160, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11245, "page_number": 8, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11246, "page_number": 90, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11247, "page_number": 103, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11248, "page_number": 18, "pdf_url": "https://esg.novatek.com.tw/upload/media/ESG-Report/2024/2024-ESG-Report.pdf"}, {"id": 11249, "page_number": 68, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11250, "page_number": 148, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11251, "page_number": 92, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11252, "page_number": 3, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11253, "page_number": 32, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11254, "page_number": 19, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11255, "page_number": 67, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11256, "page_number": 114, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11257, "page_number": 10, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11258, "page_number": 86, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11259, "page_number": 42, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11260, "page_number": 149, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11261, "page_number": 39, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11262, "page_number": 77, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11263, "page_number": 133, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11264, "page_number": 112, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11265, "page_number": 63, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11266, "page_number": 71, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11267, "page_number": 15, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11268, "page_number": 72, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11269, "page_number": 85, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11270, "page_number": 143, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11271, "page_number": 92, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11272, "page_number": 117, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11273, "page_number": 11, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11274, "page_number": 35, "pdf_url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf"}, {"id": 11275, "page_number": 35, "pdf_url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001"}, {"id": 11276, "page_number": 237, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11277, "page_number": 61, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11278, "page_number": 154, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11279, "page_number": 99, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11280, "page_number": 61, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11281, "page_number": 42, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11282, "page_number": 144, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11283, "page_number": 55, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11284, "page_number": 147, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11285, "page_number": 67, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11286, "page_number": 65, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11287, "page_number": 17, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11288, "page_number": 55, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11289, "page_number": 50, "pdf_url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html"}, {"id": 11290, "page_number": 45, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11291, "page_number": 106, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11292, "page_number": 7, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11293, "page_number": 68, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11294, "page_number": 166, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11295, "page_number": 9, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11296, "page_number": 69, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11297, "page_number": 66, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11298, "page_number": 26, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11299, "page_number": 47, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11300, "page_number": 19, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11301, "page_number": 64, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11302, "page_number": 192, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11303, "page_number": 41, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11304, "page_number": 196, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11305, "page_number": 71, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11306, "page_number": 66, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11307, "page_number": 109, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11308, "page_number": 97, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11309, "page_number": 126, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11310, "page_number": 16, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11311, "page_number": 64, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11312, "page_number": 42, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11313, "page_number": 91, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11314, "page_number": 150, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11315, "page_number": 163, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11316, "page_number": 69, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11317, "page_number": 37, "pdf_url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001"}, {"id": 11318, "page_number": 79, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11319, "page_number": 63, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11320, "page_number": 125, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11321, "page_number": 132, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11322, "page_number": 73, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11323, "page_number": 237, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11324, "page_number": 70, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11325, "page_number": 202, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11326, "page_number": 107, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11327, "page_number": 69, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11328, "page_number": 84, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11329, "page_number": 108, "pdf_url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001"}, {"id": 11330, "page_number": 38, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11331, "page_number": 96, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11332, "page_number": 142, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11333, "page_number": 108, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11334, "page_number": 68, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11335, "page_number": 238, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11336, "page_number": 98, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11337, "page_number": 8, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11338, "page_number": 163, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11339, "page_number": 62, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11340, "page_number": 106, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11341, "page_number": 15, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11342, "page_number": 41, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11343, "page_number": 18, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11344, "page_number": 10, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11345, "page_number": 86, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11346, "page_number": 38, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11347, "page_number": 152, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11348, "page_number": 93, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11349, "page_number": 196, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11350, "page_number": 10, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11351, "page_number": 115, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11352, "page_number": 50, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11353, "page_number": 50, "pdf_url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf"}, {"id": 11354, "page_number": 217, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11355, "page_number": 16, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11356, "page_number": 40, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11357, "page_number": 44, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11358, "page_number": 50, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11359, "page_number": 81, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11360, "page_number": 197, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11361, "page_number": 47, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11362, "page_number": 11, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11363, "page_number": 111, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11364, "page_number": 80, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11365, "page_number": 37, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11366, "page_number": 92, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11367, "page_number": 46, "pdf_url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html"}, {"id": 11368, "page_number": 224, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11369, "page_number": 112, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11370, "page_number": 118, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11371, "page_number": 24, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11372, "page_number": 147, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11373, "page_number": 75, "pdf_url": "https://www.yuanta.com/Files/TCFDReport/2024/TW/2024TCFD_Report_TC.pdf"}, {"id": 11374, "page_number": 61, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11375, "page_number": 21, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11376, "page_number": 29, "pdf_url": "https://esg.novatek.com.tw/upload/media/ESG-Report/2024/2024-ESG-Report.pdf"}, {"id": 11377, "page_number": 161, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11378, "page_number": 89, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11379, "page_number": 10, "pdf_url": "https://media-ctbc.todayir.com/pdf/esg_report/2024/2024_Sustainability_Report_CN.pdf"}, {"id": 11380, "page_number": 34, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11381, "page_number": 198, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11382, "page_number": 33, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11383, "page_number": 86, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11384, "page_number": 62, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11385, "page_number": 74, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11386, "page_number": 9, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11387, "page_number": 153, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11388, "page_number": 81, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11389, "page_number": 115, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11390, "page_number": 44, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11391, "page_number": 64, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11392, "page_number": 68, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11393, "page_number": 121, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11394, "page_number": 15, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11395, "page_number": 88, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11396, "page_number": 10, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11397, "page_number": 58, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11398, "page_number": 3, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11399, "page_number": 22, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11400, "page_number": 78, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11401, "page_number": 86, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11402, "page_number": 166, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11403, "page_number": 139, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11404, "page_number": 14, "pdf_url": "https://www.nanya.com/ESG/storage/file/e3e8387b-3a38-4f10-b520-779f221bf0e9?v=1774280210"}, {"id": 11405, "page_number": 65, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11406, "page_number": 95, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11407, "page_number": 85, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11408, "page_number": 3, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11409, "page_number": 114, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11410, "page_number": 107, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11411, "page_number": 131, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11412, "page_number": 12, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11413, "page_number": 58, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11414, "page_number": 3, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11415, "page_number": 144, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11416, "page_number": 75, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11417, "page_number": 125, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11418, "page_number": 70, "pdf_url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf"}, {"id": 11419, "page_number": 113, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11420, "page_number": 189, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11421, "page_number": 61, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11422, "page_number": 115, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11423, "page_number": 32, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11424, "page_number": 46, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11425, "page_number": 153, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11426, "page_number": 86, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11427, "page_number": 29, "pdf_url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html"}, {"id": 11428, "page_number": 53, "pdf_url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf"}, {"id": 11429, "page_number": 4, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11430, "page_number": 131, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11431, "page_number": 68, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11432, "page_number": 133, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11433, "page_number": 67, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11434, "page_number": 88, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11435, "page_number": 39, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11436, "page_number": 52, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11437, "page_number": 115, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11438, "page_number": 5, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11439, "page_number": 57, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11440, "page_number": 128, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11441, "page_number": 41, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11442, "page_number": 4, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11443, "page_number": 48, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11444, "page_number": 21, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11445, "page_number": 63, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11446, "page_number": 48, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11447, "page_number": 208, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11448, "page_number": 225, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11449, "page_number": 73, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11450, "page_number": 106, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11451, "page_number": 102, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11452, "page_number": 133, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11453, "page_number": 35, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11454, "page_number": 60, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11455, "page_number": 112, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11456, "page_number": 68, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11457, "page_number": 56, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11458, "page_number": 76, "pdf_url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001"}, {"id": 11459, "page_number": 71, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11460, "page_number": 17, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11461, "page_number": 61, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11462, "page_number": 4, "pdf_url": "https://www.yuanta.com/Files/TCFDReport/2024/TW/2024TCFD_Report_TC.pdf"}, {"id": 11463, "page_number": 5, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11464, "page_number": 78, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11465, "page_number": 54, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11466, "page_number": 115, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11467, "page_number": 83, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11468, "page_number": 49, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11469, "page_number": 125, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11470, "page_number": 50, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11471, "page_number": 40, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11472, "page_number": 184, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11473, "page_number": 13, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11474, "page_number": 75, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11475, "page_number": 101, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11476, "page_number": 10, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11477, "page_number": 52, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11478, "page_number": 57, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11479, "page_number": 90, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11480, "page_number": 53, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11481, "page_number": 134, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11482, "page_number": 110, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11483, "page_number": 54, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11484, "page_number": 53, "pdf_url": "https://www.yuanta.com/Files/TCFDReport/2024/TW/2024TCFD_Report_TC.pdf"}, {"id": 11485, "page_number": 37, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11486, "page_number": 42, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11487, "page_number": 102, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11488, "page_number": 172, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11489, "page_number": 18, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11490, "page_number": 99, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11491, "page_number": 4, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11492, "page_number": 131, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11493, "page_number": 15, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11494, "page_number": 108, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11495, "page_number": 64, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11496, "page_number": 9, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11497, "page_number": 87, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11498, "page_number": 48, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11499, "page_number": 169, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11500, "page_number": 76, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11501, "page_number": 3, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11502, "page_number": 56, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11503, "page_number": 90, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11504, "page_number": 7, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11505, "page_number": 133, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11506, "page_number": 98, "pdf_url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf"}, {"id": 11507, "page_number": 243, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11508, "page_number": 116, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11509, "page_number": 89, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11510, "page_number": 132, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11511, "page_number": 14, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11512, "page_number": 251, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11513, "page_number": 112, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11514, "page_number": 95, "pdf_url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf"}, {"id": 11515, "page_number": 163, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11516, "page_number": 25, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11517, "page_number": 48, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11518, "page_number": 34, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11519, "page_number": 222, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11520, "page_number": 142, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11521, "page_number": 215, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11522, "page_number": 124, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11523, "page_number": 40, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11524, "page_number": 97, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11525, "page_number": 8, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11526, "page_number": 169, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11527, "page_number": 69, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11528, "page_number": 11, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11529, "page_number": 3, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11530, "page_number": 5, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11531, "page_number": 85, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11532, "page_number": 83, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11533, "page_number": 11, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11534, "page_number": 4, "pdf_url": "https://www.sinopac.com/esg/files/tw/2024/2024CSR.pdf"}, {"id": 11535, "page_number": 33, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11536, "page_number": 201, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11537, "page_number": 81, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11538, "page_number": 106, "pdf_url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf"}, {"id": 11539, "page_number": 58, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11540, "page_number": 139, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11541, "page_number": 43, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11542, "page_number": 128, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11543, "page_number": 31, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11544, "page_number": 110, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11545, "page_number": 120, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11546, "page_number": 110, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11547, "page_number": 164, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11548, "page_number": 34, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11549, "page_number": 36, "pdf_url": "https://media-ctbc.todayir.com/pdf/esg_report/2024/2024_Sustainability_Report_CN.pdf"}, {"id": 11550, "page_number": 140, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11551, "page_number": 107, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11552, "page_number": 14, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11553, "page_number": 9, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11554, "page_number": 37, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11555, "page_number": 3, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11556, "page_number": 110, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11557, "page_number": 145, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11558, "page_number": 236, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11559, "page_number": 69, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11560, "page_number": 66, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11561, "page_number": 175, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11562, "page_number": 153, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11563, "page_number": 53, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11564, "page_number": 52, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11565, "page_number": 98, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11566, "page_number": 25, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11567, "page_number": 12, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11568, "page_number": 42, "pdf_url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html"}, {"id": 11569, "page_number": 34, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11570, "page_number": 152, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11571, "page_number": 113, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11572, "page_number": 138, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11573, "page_number": 46, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11574, "page_number": 15, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11575, "page_number": 17, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11576, "page_number": 163, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11577, "page_number": 63, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11578, "page_number": 60, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11579, "page_number": 95, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11580, "page_number": 33, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11581, "page_number": 57, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11582, "page_number": 94, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11583, "page_number": 4, "pdf_url": "https://www.yuanta.com/Files/TCFDReport/2024/TW/2024TCFD_Report_TC.pdf"}, {"id": 11584, "page_number": 128, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11585, "page_number": 41, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11586, "page_number": 3, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11587, "page_number": 62, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11588, "page_number": 89, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11589, "page_number": 3, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11590, "page_number": 17, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11591, "page_number": 104, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11592, "page_number": 101, "pdf_url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001"}, {"id": 11593, "page_number": 59, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11594, "page_number": 11, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11595, "page_number": 60, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11596, "page_number": 119, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11597, "page_number": 57, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11598, "page_number": 69, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11599, "page_number": 38, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11600, "page_number": 65, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11601, "page_number": 61, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11602, "page_number": 136, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11603, "page_number": 48, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11604, "page_number": 70, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11605, "page_number": 47, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11606, "page_number": 188, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11607, "page_number": 61, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11608, "page_number": 120, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11609, "page_number": 45, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11610, "page_number": 188, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11611, "page_number": 8, "pdf_url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf"}, {"id": 11612, "page_number": 6, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11613, "page_number": 166, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11614, "page_number": 7, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11615, "page_number": 83, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11616, "page_number": 148, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11617, "page_number": 91, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11618, "page_number": 68, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11619, "page_number": 94, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11620, "page_number": 26, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11621, "page_number": 188, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11622, "page_number": 146, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11623, "page_number": 118, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11624, "page_number": 64, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11625, "page_number": 35, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11626, "page_number": 176, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11627, "page_number": 87, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11628, "page_number": 58, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11629, "page_number": 83, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11630, "page_number": 65, "pdf_url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html"}, {"id": 11631, "page_number": 102, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11632, "page_number": 96, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11633, "page_number": 116, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11634, "page_number": 88, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11635, "page_number": 33, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11636, "page_number": 90, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11637, "page_number": 68, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11638, "page_number": 46, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11639, "page_number": 52, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11640, "page_number": 99, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11641, "page_number": 82, "pdf_url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html"}, {"id": 11642, "page_number": 85, "pdf_url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001"}, {"id": 11643, "page_number": 99, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11644, "page_number": 47, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11645, "page_number": 59, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11646, "page_number": 132, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11647, "page_number": 6, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11648, "page_number": 46, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11649, "page_number": 105, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11650, "page_number": 105, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11651, "page_number": 108, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11652, "page_number": 45, "pdf_url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001"}, {"id": 11653, "page_number": 94, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11654, "page_number": 246, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11655, "page_number": 16, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11656, "page_number": 4, "pdf_url": "https://www.sinopac.com/esg/files/tw/2024/2024CSR.pdf"}, {"id": 11657, "page_number": 3, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11658, "page_number": 43, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11659, "page_number": 76, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11660, "page_number": 14, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11661, "page_number": 10, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11662, "page_number": 84, "pdf_url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf"}, {"id": 11663, "page_number": 15, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11664, "page_number": 108, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11665, "page_number": 62, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11666, "page_number": 208, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11667, "page_number": 64, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11668, "page_number": 56, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11669, "page_number": 51, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11670, "page_number": 179, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11671, "page_number": 45, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11672, "page_number": 113, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11673, "page_number": 107, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11674, "page_number": 72, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11675, "page_number": 160, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11676, "page_number": 113, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11677, "page_number": 134, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11678, "page_number": 119, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11679, "page_number": 111, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11680, "page_number": 79, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11681, "page_number": 4, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11682, "page_number": 51, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11683, "page_number": 19, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11684, "page_number": 178, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11685, "page_number": 140, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11686, "page_number": 39, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11687, "page_number": 4, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11688, "page_number": 141, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11689, "page_number": 153, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11690, "page_number": 211, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11691, "page_number": 102, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11692, "page_number": 134, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11693, "page_number": 69, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11694, "page_number": 36, "pdf_url": "https://esg.novatek.com.tw/upload/media/ESG-Report/2024/2024-ESG-Report.pdf"}, {"id": 11695, "page_number": 25, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11696, "page_number": 94, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11697, "page_number": 44, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11698, "page_number": 103, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11699, "page_number": 111, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11700, "page_number": 66, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11701, "page_number": 125, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11702, "page_number": 9, "pdf_url": "https://www.nanya.com/ESG/storage/file/e3e8387b-3a38-4f10-b520-779f221bf0e9?v=1774280210"}, {"id": 11703, "page_number": 56, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11704, "page_number": 15, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11705, "page_number": 32, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11706, "page_number": 24, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11707, "page_number": 41, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11708, "page_number": 33, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11709, "page_number": 179, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11710, "page_number": 83, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11711, "page_number": 94, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11712, "page_number": 108, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11713, "page_number": 48, "pdf_url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html"}, {"id": 11714, "page_number": 49, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11715, "page_number": 212, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11716, "page_number": 99, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11717, "page_number": 103, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11718, "page_number": 56, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11719, "page_number": 127, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11720, "page_number": 107, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11721, "page_number": 103, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11722, "page_number": 8, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11723, "page_number": 126, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11724, "page_number": 20, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11725, "page_number": 92, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11726, "page_number": 68, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11727, "page_number": 148, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11728, "page_number": 145, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11729, "page_number": 2, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11730, "page_number": 87, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11731, "page_number": 180, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11732, "page_number": 133, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11733, "page_number": 19, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11734, "page_number": 13, "pdf_url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf"}, {"id": 11735, "page_number": 65, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11736, "page_number": 32, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11737, "page_number": 33, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11738, "page_number": 65, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11739, "page_number": 68, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11740, "page_number": 130, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11741, "page_number": 87, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11742, "page_number": 109, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11743, "page_number": 116, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11744, "page_number": 32, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11745, "page_number": 3, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11746, "page_number": 39, "pdf_url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf"}, {"id": 11747, "page_number": 158, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11748, "page_number": 45, "pdf_url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html"}, {"id": 11749, "page_number": 92, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11750, "page_number": 130, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11751, "page_number": 103, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11752, "page_number": 89, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11753, "page_number": 78, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11754, "page_number": 89, "pdf_url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf"}, {"id": 11755, "page_number": 59, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11756, "page_number": 49, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11757, "page_number": 95, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11758, "page_number": 102, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11759, "page_number": 39, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11760, "page_number": 107, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11761, "page_number": 185, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11762, "page_number": 120, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11763, "page_number": 43, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11764, "page_number": 160, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11765, "page_number": 131, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11766, "page_number": 158, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11767, "page_number": 85, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11768, "page_number": 4, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11769, "page_number": 84, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11770, "page_number": 13, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11771, "page_number": 193, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11772, "page_number": 127, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11773, "page_number": 29, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11774, "page_number": 173, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11775, "page_number": 124, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11776, "page_number": 63, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11777, "page_number": 190, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11778, "page_number": 240, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11779, "page_number": 24, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11780, "page_number": 15, "pdf_url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001"}, {"id": 11781, "page_number": 69, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11782, "page_number": 24, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11783, "page_number": 24, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11784, "page_number": 4, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11785, "page_number": 98, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11786, "page_number": 27, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11787, "page_number": 30, "pdf_url": "https://esg.megaholdings.com.tw/apifrontend/file/pdf/20250703140425535_%E5%85%86%E8%B1%90%E9%87%91%E6%8E%A72024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_%E4%B8%AD%E6%96%87%E7%89%88.pdf"}, {"id": 11788, "page_number": 170, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11789, "page_number": 75, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11790, "page_number": 134, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11791, "page_number": 187, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11792, "page_number": 75, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11793, "page_number": 6, "pdf_url": "https://www.pharmaessentia-esg.com/uploads/images/download/PEC2024CS_Report.pdf"}, {"id": 11794, "page_number": 83, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11795, "page_number": 86, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11796, "page_number": 23, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11797, "page_number": 76, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11798, "page_number": 36, "pdf_url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf"}, {"id": 11799, "page_number": 43, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11800, "page_number": 95, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11801, "page_number": 35, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11802, "page_number": 76, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11803, "page_number": 80, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11804, "page_number": 126, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11805, "page_number": 76, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11806, "page_number": 70, "pdf_url": "https://www.fpg.com.tw/uploads/images/ESG/%E5%8F%B0%E5%A1%912024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11807, "page_number": 81, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11808, "page_number": 224, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11809, "page_number": 145, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11810, "page_number": 59, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11811, "page_number": 94, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11812, "page_number": 47, "pdf_url": "https://media-ctbc.todayir.com/pdf/esg_report/2024/2024_Sustainability_Report_CN.pdf"}, {"id": 11813, "page_number": 181, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11814, "page_number": 45, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11815, "page_number": 24, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11816, "page_number": 114, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11817, "page_number": 70, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11818, "page_number": 43, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11819, "page_number": 124, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11820, "page_number": 65, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11821, "page_number": 56, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11822, "page_number": 63, "pdf_url": "https://www.scsb.com.tw/content/csr/files/csr03_a/2024report.pdf"}, {"id": 11823, "page_number": 55, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11824, "page_number": 152, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11825, "page_number": 87, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11826, "page_number": 110, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11827, "page_number": 79, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11828, "page_number": 65, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11829, "page_number": 153, "pdf_url": "https://www.tsholdings.com.tw/tsh/responsibility/files/CSR-report/2024-CSR-report_c.pdf"}, {"id": 11830, "page_number": 56, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11831, "page_number": 181, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11832, "page_number": 165, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11833, "page_number": 141, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11834, "page_number": 67, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11835, "page_number": 104, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11836, "page_number": 57, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11837, "page_number": 82, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11838, "page_number": 10, "pdf_url": "https://www.yuanta.com/Files/TCFDReport/2024/TW/2024TCFD_Report_TC.pdf"}, {"id": 11839, "page_number": 38, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11840, "page_number": 9, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11841, "page_number": 24, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11842, "page_number": 57, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11843, "page_number": 29, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11844, "page_number": 84, "pdf_url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf"}, {"id": 11845, "page_number": 85, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11846, "page_number": 4, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11847, "page_number": 4, "pdf_url": "https://www.yuanta.com/Files/TCFDReport/2024/TW/2024TCFD_Report_TC.pdf"}, {"id": 11848, "page_number": 77, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11849, "page_number": 56, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11850, "page_number": 142, "pdf_url": "https://www.cathayholdings.com/holdings/-/media/97602d5240c34490b999bebd41fb4e5f.pdf?sc_lang=zh-tw"}, {"id": 11851, "page_number": 4, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11852, "page_number": 76, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11853, "page_number": 47, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11854, "page_number": 69, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11855, "page_number": 67, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11856, "page_number": 30, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11857, "page_number": 225, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11858, "page_number": 7, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11859, "page_number": 130, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11860, "page_number": 37, "pdf_url": "https://www.yuanta.com/Files/TCFDReport/2024/TW/2024TCFD_Report_TC.pdf"}, {"id": 11861, "page_number": 147, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11862, "page_number": 11, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11863, "page_number": 31, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11864, "page_number": 123, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11865, "page_number": 104, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11866, "page_number": 109, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11867, "page_number": 136, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11868, "page_number": 74, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11869, "page_number": 66, "pdf_url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf"}, {"id": 11870, "page_number": 96, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11871, "page_number": 102, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11872, "page_number": 29, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11873, "page_number": 236, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11874, "page_number": 216, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11875, "page_number": 27, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11876, "page_number": 101, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11877, "page_number": 101, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11878, "page_number": 59, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11879, "page_number": 76, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11880, "page_number": 33, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11881, "page_number": 65, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11882, "page_number": 9, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11883, "page_number": 4, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11884, "page_number": 3, "pdf_url": "https://www.nanya.com/ESG/storage/file/e3e8387b-3a38-4f10-b520-779f221bf0e9?v=1774280210"}, {"id": 11885, "page_number": 109, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11886, "page_number": 85, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11887, "page_number": 32, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11888, "page_number": 214, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11889, "page_number": 63, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11890, "page_number": 208, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11891, "page_number": 17, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11892, "page_number": 40, "pdf_url": "https://yageogroup.com/content/Resource%20Library/Compliance%20Report/YAGEO_ESG2024_tw.pdf"}, {"id": 11893, "page_number": 11, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11894, "page_number": 133, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11895, "page_number": 31, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11896, "page_number": 123, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11897, "page_number": 9, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11898, "page_number": 31, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11899, "page_number": 262, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11900, "page_number": 34, "pdf_url": "https://esg.novatek.com.tw/upload/media/ESG-Report/2024/2024-ESG-Report.pdf"}, {"id": 11901, "page_number": 192, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11902, "page_number": 140, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11903, "page_number": 79, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11904, "page_number": 59, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11905, "page_number": 36, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11906, "page_number": 42, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11907, "page_number": 8, "pdf_url": "https://www.nanya.com/ESG/storage/file/e3e8387b-3a38-4f10-b520-779f221bf0e9?v=1774280210"}, {"id": 11908, "page_number": 92, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11909, "page_number": 4, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11910, "page_number": 109, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11911, "page_number": 32, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11912, "page_number": 41, "pdf_url": "https://www.largan.com.tw/tw/tool-download/esg_1_files/file/19/2024%E5%B9%B4ESG%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8?note="}, {"id": 11913, "page_number": 77, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11914, "page_number": 83, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11915, "page_number": 142, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11916, "page_number": 10, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11917, "page_number": 74, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11918, "page_number": 103, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11919, "page_number": 64, "pdf_url": "https://csr.firstholding.com.tw/tc/doc/reports/20251631443101222245124_tc.pdf"}, {"id": 11920, "page_number": 50, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11921, "page_number": 79, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11922, "page_number": 2, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11923, "page_number": 118, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11924, "page_number": 155, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11925, "page_number": 3, "pdf_url": "https://esg.wanhai.com/wanhai/public/uploads/files/0befa0a821f06b463a7fe253ba59cdde.pdf"}, {"id": 11926, "page_number": 26, "pdf_url": "https://www.pegatroncorp.com/media/20250826083546321_2024_CSR_ZH.pdf"}, {"id": 11927, "page_number": 92, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11928, "page_number": 84, "pdf_url": "https://www.esunfhc.com/zh-tw/-/media/ESUNFHC/Files/CSR/FHC-CSR-Report/2024-Sustainability-ReportChinese.pdf"}, {"id": 11929, "page_number": 113, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11930, "page_number": 70, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11931, "page_number": 69, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11932, "page_number": 126, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11933, "page_number": 21, "pdf_url": "https://www.kgi.com/zh-tw/-/media/files/cdf/esg/download/reports-and-certificates/reports/2024esgreport.pdf"}, {"id": 11934, "page_number": 18, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11935, "page_number": 167, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11936, "page_number": 7, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11937, "page_number": 23, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11938, "page_number": 182, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11939, "page_number": 51, "pdf_url": "https://www.alchip.com/upload/2025_12_30/3_202512301527131uw1v1jhM1.pdf"}, {"id": 11940, "page_number": 89, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11941, "page_number": 69, "pdf_url": "https://www.evacsr.com/archive/doc/download/EVA_CSR_CH_2024.pdf"}, {"id": 11942, "page_number": 226, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11943, "page_number": 120, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11944, "page_number": 109, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11945, "page_number": 132, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11946, "page_number": 78, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11947, "page_number": 33, "pdf_url": "https://www.emctw.com/upload/media/New_CSR/csr_report/2024_EMC_ESG%20report_TW.pdf"}, {"id": 11948, "page_number": 222, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11949, "page_number": 109, "pdf_url": "https://www.liteon.com/upload/media/report_over_20mb/%E3%80%90CH%E3%80%9120250804_%E5%85%89%E5%AF%B6%E7%A7%91%E6%8A%80_ESG_Final.pdf"}, {"id": 11950, "page_number": 131, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11951, "page_number": 102, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11952, "page_number": 3, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11953, "page_number": 68, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11954, "page_number": 21, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11955, "page_number": 100, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11956, "page_number": 37, "pdf_url": "https://fpcc-esg.com/upload/files/f_250609091453.pdf"}, {"id": 11957, "page_number": 77, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11958, "page_number": 31, "pdf_url": "https://media.taiwancement.com/web_tcc/comm/pdf/Sustainability_Report/2024/TW/%E5%8F%B0%E6%B3%A52024%E5%B9%B4%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11959, "page_number": 13, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11960, "page_number": 3, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11961, "page_number": 119, "pdf_url": "https://www.accton.com.tw/wp-content/uploads/2025/06/Accton-2024ESG-CH.pdf"}, {"id": 11962, "page_number": 169, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11963, "page_number": 102, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 11964, "page_number": 11, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11965, "page_number": 43, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11966, "page_number": 35, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11967, "page_number": 18, "pdf_url": "https://esg.sp88.tw/upload/pj/202508071622071323.pdf"}, {"id": 11968, "page_number": 42, "pdf_url": "https://www.7-11.com.tw/Company/esg/images/report/n2024_report_all_CH.pdf"}, {"id": 11969, "page_number": 51, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11970, "page_number": 14, "pdf_url": "https://www.hotaimotor.com.tw/htfile/report-files/1758159596647/2024%20%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A%E6%9B%B8.pdf"}, {"id": 11971, "page_number": 109, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11972, "page_number": 93, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11973, "page_number": 165, "pdf_url": "https://esg.tcfhc.com.tw/uploads/download_item/download_file_zh/14/2024_ESG_REPORT_zh.pdf"}, {"id": 11974, "page_number": 3, "pdf_url": "https://www.wiwynn.com/hubfs/ESG/2025/files/Wiwynn_Sustainability_Report_ZH.pdf#pdfjs.action=download"}, {"id": 11975, "page_number": 59, "pdf_url": "https://corp.taiwanmobile.com/pdf/2024_C_ESG.pdf"}, {"id": 11976, "page_number": 194, "pdf_url": "https://www.umc.com/upload/media/07_Sustainability/72_Reports_and_Results/1_Corporate_Sustainability_Reports/CSR_Reports/CS_Reort_chinese_pdf/2024_CSR_report_chi/UMC-2024-CH-elink.pdf"}, {"id": 11977, "page_number": 89, "pdf_url": "https://esg.yangming.com/upload/esg_custom_sustainability_report_document_files/twL_esg_custom_sustainability_report_document_23I14_ERqoPnY786.pdf"}, {"id": 11978, "page_number": 11, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11979, "page_number": 228, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11980, "page_number": 190, "pdf_url": "https://www.aseglobal.com/ch/pdf/aseh-2024-csr-ch-final.pdf"}, {"id": 11981, "page_number": 53, "pdf_url": "https://www.csc.com.tw/csc/esg/pdf/hr-2024.pdf"}, {"id": 11982, "page_number": 112, "pdf_url": "https://www.chaileaseholding.com/CSR/ReportDownload"}, {"id": 11983, "page_number": 47, "pdf_url": "https://www.quantatw.com/quanta/ESG/CH/Quanta_ESG_CN_2024.pdf"}, {"id": 11984, "page_number": 41, "pdf_url": "https://www.cht.com.tw/home/cht/-/media/web/pdf/sustainability/csr-report-download/csr/2024/2024-esg-report-ch.pdf?sc_lang=zh-tw"}, {"id": 11985, "page_number": 92, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11986, "page_number": 13, "pdf_url": "https://d86o2zu8ugzlg.cloudfront.net/reports/CSR/2024-MediaTek-ESG-Report_Chinese.pdf"}, {"id": 11987, "page_number": 77, "pdf_url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001"}, {"id": 11988, "page_number": 47, "pdf_url": "https://corporate.fetnet.net/content/corp/tw/CSR/ReportDownload.html"}, {"id": 11989, "page_number": 243, "pdf_url": "https://esg.tsmc.com/zh-Hant/resources/ESG-data-hub?tab=reportbuilder"}, {"id": 11990, "page_number": 216, "pdf_url": "https://esg.deltaww.com/CSR-Reports"}, {"id": 11991, "page_number": 137, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11992, "page_number": 242, "pdf_url": "https://advcloudfiles.advantech.com/csr/Report/2024ESG.pdf"}, {"id": 11993, "page_number": 9, "pdf_url": "https://esg.fubonlife.com.tw/esg-report"}, {"id": 11994, "page_number": 181, "pdf_url": "https://esg.wistron.com/ch/report-download/esg/NoakpM47xGKX/2024SustainabilityReportCH.pdf"}, {"id": 11995, "page_number": 85, "pdf_url": "https://www.avc.co/Portals/0/zh-tw/FileUpload/%E4%BC%81%E6%A5%AD%E8%B2%AC%E4%BB%BB/2024%E6%B0%B8%E7%BA%8C%E5%A0%B1%E5%91%8A.pdf?ran=001"}, {"id": 11996, "page_number": 75, "pdf_url": "https://www.yuanta.com/Files/TCFDReport/2024/TW/2024TCFD_Report_TC.pdf"}, {"id": 11997, "page_number": 292, "pdf_url": "https://www.hnfhc.com.tw/uploads/file/20250731170734721493.pdf"}, {"id": 11998, "page_number": 87, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}, {"id": 11999, "page_number": 151, "pdf_url": "https://www.realtek.com/images/csr/2024.pdf"}, {"id": 12000, "page_number": 18, "pdf_url": "https://image.honhai.com/upload/202512/global/HH_SR_2024_-_Chinese_(HD)_-_04_Dec_(1)_20251231_7009.pdf"}]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/pdf,*/*",
    "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
}

# ─────────────────────────────────────────────────────────────────────────────
# Step 1：自動下載
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("Step 1：自動下載 PDF")
print("="*60)

for item in tqdm(URL_DATA, desc="下載進度"):
    url  = item['url']
    dest = CACHE_DIR / item['cache_filename']

    # 已有有效快取，跳過
    if dest.exists() and dest.stat().st_size > 1000:
        with open(dest, 'rb') as f:
            if f.read(5).startswith(b'%PDF'):
                print(f"  ⏭  已快取：{item['cache_filename']}")
                continue
        dest.unlink()  # 無效檔刪掉重下

    try:
        referer = "/".join(url.split("/")[:3]) + "/"
        resp = requests.get(url, headers={**HEADERS, "Referer": referer}, timeout=120, stream=True)
        if resp.status_code != 200:
            print(f"  ✗  HTTP {resp.status_code}：{url}")
            continue
        with open(dest, 'wb') as f:
            for chunk in resp.iter_content(65536):
                f.write(chunk)
        with open(dest, 'rb') as f:
            valid = f.read(5).startswith(b'%PDF')
        if not valid:
            dest.unlink()
            print(f"  ✗  非有效 PDF：{url}")
        else:
            print(f"  ✅ 下載成功：{item['cache_filename']}")
    except Exception as e:
        print(f"  ✗  {e}：{url}")

    time.sleep(0.3)

# ─────────────────────────────────────────────────────────────────────────────
# Step 2：顯示狀態 & 待補檔清單
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("Step 2：快取狀態")
print("="*60)

pending = []
for item in URL_DATA:
    dest = CACHE_DIR / item['cache_filename']
    if dest.exists() and dest.stat().st_size > 1000:
        with open(dest, 'rb') as f:
            valid = f.read(5).startswith(b'%PDF')
        if valid:
            continue
    pending.append(item)

if pending:
    print(f"\n⚠  以下 {len(pending)} 份 PDF 尚未就緒，請手動下載後放入 output/_cache/ 並改成對應檔名：\n")
    print(f"  {'快取檔名':<38}  {'關聯id數':>6}  URL")
    print(f"  {'-'*38}  {'-'*6}  {'-'*50}")
    for item in pending:
        print(f"  {item['cache_filename']:<38}  {item['id_count']:>6}  {item['url']}")
    print(f"\n➡  補完後重新執行此腳本，已快取的不會重複下載。")
    print("   按 Enter 繼續處理已就緒的部分，或 Ctrl+C 中止...", end="")
    try:
        input()
    except KeyboardInterrupt:
        print("\n中止。")
        exit()
else:
    print("🎉 全部 49 份 PDF 已就緒！")

# ─────────────────────────────────────────────────────────────────────────────
# Step 3：為每個 id 產生 {id}_full.pdf 與 {id}_pages.pdf
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("Step 3：產生每個 id 的 PDF 檔案")
print("="*60)

# 建立 url -> 有效快取路徑的對應
url_to_cache = {}
for item in URL_DATA:
    dest = CACHE_DIR / item['cache_filename']
    if dest.exists() and dest.stat().st_size > 1000:
        with open(dest, 'rb') as f:
            if f.read(5).startswith(b'%PDF'):
                url_to_cache[item['url']] = dest

df = pd.DataFrame(DF_RECORDS).sort_values('id').reset_index(drop=True)

results = []
skipped = []

for _, row in tqdm(df.iterrows(), total=len(df), desc="處理進度"):
    rid      = int(row['id'])
    page_num = int(row['page_number'])
    url      = row['pdf_url']
    cache    = url_to_cache.get(url)

    if cache is None:
        skipped.append(rid)
        continue

    full_dest = FULL_DIR / f"{rid}_full.pdf"
    page_dest = PAGE_DIR / f"{rid}_pages.pdf"

    # 複製完整 PDF
    try:
        shutil.copy2(cache, full_dest)
        full_ok = True
    except Exception as e:
        print(f"  ✗  id={rid} 複製失敗：{e}")
        full_ok = False

    # 截取三頁（page_num-1, page_num, page_num+1）
    try:
        reader  = PdfReader(str(cache))
        total_p = len(reader.pages)
        indices = sorted(set([
            max(0, page_num - 2),
            page_num - 1,
            min(total_p - 1, page_num),
        ]))
        writer = PdfWriter()
        for idx in indices:
            writer.add_page(reader.pages[idx])
        with open(page_dest, 'wb') as f:
            writer.write(f)
        page_ok = True
    except Exception as e:
        print(f"  ✗  id={rid} 截頁失敗：{e}")
        page_ok = False

    if full_ok and page_ok:
        results.append({
            'id':            rid,
            'page_number':   page_num,
            'page_pdf_path': str(page_dest),
            'full_pdf_path': str(full_dest),
        })
    else:
        for p in [full_dest, page_dest]:
            if p.exists():
                p.unlink()
        skipped.append(rid)

print(f"\n  成功：{len(results)} 筆　跳過：{len(skipped)} 筆")
if skipped:
    print(f"  跳過的 id：{skipped[:20]}{'  ...' if len(skipped) > 20 else ''}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 4：輸出 result.csv
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("Step 4：輸出 result.csv")
print("="*60)

result_df = pd.DataFrame(results).sort_values('id').reset_index(drop=True)
result_df.to_csv(OUTPUT_CSV, index=False)

print(f"\n✅ 完成！output/result.csv　共 {len(result_df)} 筆")