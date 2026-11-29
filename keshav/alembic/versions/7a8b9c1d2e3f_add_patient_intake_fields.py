"""add_patient_intake_fields

Revision ID: 7a8b9c1d2e3f
Revises: ec4d280c3836
Create Date: 2026-11-25 18:20:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '7a8b9c1d2e3f'
down_revision: Union[str, None] = 'ec4d280c3836'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('studies', schema=None) as batch_op:
        batch_op.add_column(sa.Column('patient_name', sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column('patient_age', sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column('patient_sex', sa.String(length=16), nullable=True))
        batch_op.add_column(sa.Column('referring_dentist', sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column('insurer', sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column('policy_number', sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column('chief_complaint', sa.Text(), nullable=True))
        batch_op.add_column(sa.Column('symptoms', sa.Text(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table('studies', schema=None) as batch_op:
        batch_op.drop_column('symptoms')
        batch_op.drop_column('chief_complaint')
        batch_op.drop_column('policy_number')
        batch_op.drop_column('insurer')
        batch_op.drop_column('referring_dentist')
        batch_op.drop_column('patient_sex')
        batch_op.drop_column('patient_age')
        batch_op.drop_column('patient_name')
