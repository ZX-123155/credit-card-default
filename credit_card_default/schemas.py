"""
Pydantic 数据模型 — API 请求校验
"""

from pydantic import BaseModel, Field


class CreditFeatures(BaseModel):
    """信用卡客户特征 — 与 UCI 原始数据字段一一对应"""

    LIMIT_BAL: float = Field(..., description="信用额度 (NT$)", examples=[50000])
    SEX: int = Field(..., description="性别 (1=男, 2=女)", ge=1, le=2, examples=[1])
    EDUCATION: int = Field(..., description="教育 (1=研究生 2=本科 3=高中 4=其他)", ge=1, le=6, examples=[2])
    MARRIAGE: int = Field(..., description="婚姻 (1=已婚 2=未婚 3=其他)", ge=0, le=3, examples=[1])
    AGE: int = Field(..., description="年龄", ge=18, le=100, examples=[35])

    PAY_1: int = Field(..., description="9月还款状态 (-1=按时 0=revolving 1~9=逾期月数)", ge=-2, le=9, examples=[0])
    PAY_2: int = Field(..., description="8月还款状态", ge=-2, le=9, examples=[0])
    PAY_3: int = Field(..., description="7月还款状态", ge=-2, le=9, examples=[0])
    PAY_4: int = Field(..., description="6月还款状态", ge=-2, le=9, examples=[0])
    PAY_5: int = Field(..., description="5月还款状态", ge=-2, le=9, examples=[0])
    PAY_6: int = Field(..., description="4月还款状态", ge=-2, le=9, examples=[0])

    BILL_AMT1: float = Field(..., description="9月账单金额", examples=[10000])
    BILL_AMT2: float = Field(..., description="8月账单金额", examples=[8000])
    BILL_AMT3: float = Field(..., description="7月账单金额", examples=[8000])
    BILL_AMT4: float = Field(..., description="6月账单金额", examples=[6000])
    BILL_AMT5: float = Field(..., description="5月账单金额", examples=[5000])
    BILL_AMT6: float = Field(..., description="4月账单金额", examples=[4000])

    PAY_AMT1: float = Field(..., description="9月还款金额", examples=[5000])
    PAY_AMT2: float = Field(..., description="8月还款金额", examples=[3000])
    PAY_AMT3: float = Field(..., description="7月还款金额", examples=[2000])
    PAY_AMT4: float = Field(..., description="6月还款金额", examples=[2000])
    PAY_AMT5: float = Field(..., description="5月还款金额", examples=[1000])
    PAY_AMT6: float = Field(..., description="4月还款金额", examples=[1000])
