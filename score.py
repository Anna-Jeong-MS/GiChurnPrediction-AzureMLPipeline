import json
import os
import logging
import traceback
import joblib
import pandas as pd

# 전역 모델 객체
model = None
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def init():
    """엔드포인트 시작 시 1번만 실행: 모델 로딩"""
    global model

    try:
        # AzureML에서 모델이 마운트되는 기본 경로
        model_dir = os.getenv("AZUREML_MODEL_DIR", "")
        logger.info(f"AZUREML_MODEL_DIR = {model_dir}")

        if not model_dir or not os.path.exists(model_dir):
            # 로컬 테스트용 fallback
            model_dir = os.getcwd()
            logger.warning(f"AZUREML_MODEL_DIR not set or not found. Using CWD: {model_dir}")

        # model.pkl 찾기
        model_path = None
        for root, _, files in os.walk(model_dir):
            if "model.pkl" in files:
                model_path = os.path.join(root, "model.pkl")
                break

        if model_path is None:
            raise FileNotFoundError(f"model.pkl not found under {model_dir}")

        logger.info(f"Loading model from: {model_path}")
        model = joblib.load(model_path)
        logger.info("Model loaded successfully")

    except Exception as e:
        logger.error("Error during init: %s", str(e))
        logger.error(traceback.format_exc())
        # init에서 예외가 나면 엔드포인트가 바로 실패하므로 그대로 raise
        raise


def _to_dataframe(data):
    """
    입력 JSON을 pandas DataFrame으로 변환.
    지원 형태:
    - {"data": [ {..}, {..} ]}
    - [{..}, {..}]
    - {..} (단일 레코드)
    """
    if isinstance(data, dict) and "data" in data:
        records = data["data"]
    else:
        records = data

    if isinstance(records, dict):
        # 단일 레코드 dict -> row 1개짜리 DataFrame
        df = pd.DataFrame([records])
    elif isinstance(records, list):
        df = pd.DataFrame(records)
    else:
        raise ValueError("입력 형식은 dict 또는 list 여야 합니다.")

    return df


def run(raw_data):
    """HTTP 요청마다 호출되는 함수."""
    try:
        logger.info(f"Raw input: {raw_data[:500]}")  # 너무 길어질 수 있으니 앞부분만

        # raw_data는 문자열(JSON)로 들어옴
        if isinstance(raw_data, str):
            data = json.loads(raw_data)
        else:
            data = raw_data  # 이미 dict로 들어온 경우 (로컬 테스트 등)

        df = _to_dataframe(data)
        logger.info(f"Input DataFrame columns: {list(df.columns)}")

        # --------- 전처리: training 때와 동일하게 one-hot 인코딩 ----------
        # training 코드에서 pd.get_dummies() 를 썼으므로 동일하게 적용
        X = pd.get_dummies(df, drop_first=True)

        # 모델이 학습된 feature 목록에 맞춰 컬럼 정렬/정규화
        if hasattr(model, "feature_names_in_"):
            feature_cols = list(model.feature_names_in_)
            X = X.reindex(columns=feature_cols, fill_value=0)
        else:
            # 구버전 sklearn 등, feature_names_in_이 없는 경우를 대비
            logger.warning("model.feature_names_in_가 없어, 입력 feature 그대로 사용합니다.")

        # --------- 예측 수행 ----------
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[:, 1].tolist()
            pred = (model.predict_proba(X)[:, 1] >= 0.5).astype(int).tolist()
        else:
            # 확률을 지원하지 않는 모델일 경우
            pred = model.predict(X).tolist()
            proba = None

        # 응답 포맷 정의
        result = {
            "predictions": pred,
        }
        if proba is not None:
            result["probabilities"] = proba

        logger.info(f"Prediction result: {result}")
        return result

    except Exception as e:
        logger.error("Error in run(): %s", str(e))
        logger.error(traceback.format_exc())
        # 에러도 JSON으로 반환해주면 디버깅에 편함
        return {"error": str(e), "trace": traceback.format_exc()}
