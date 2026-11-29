"""add_feedback_events_table

Revision ID: 9b1c2d3e4f5a
Revises: 7a8b9c1d2e3f
Create Date: 2026-11-26 17:35:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '9b1c2d3e4f5a'
down_revision: Union[str, None] = '7a8b9c1d2e3f'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'feedback_events',
        sa.Column('id', sa.String(length=64), nullable=False),
        sa.Column('study_id', sa.String(length=64), nullable=False),
        sa.Column('finding_id', sa.String(length=64), nullable=False),
        sa.Column('original_class', sa.String(length=64), nullable=False),
        sa.Column('original_fdi', sa.Integer(), nullable=True),
        sa.Column('geometry_ref', sa.Text(), nullable=True),
        sa.Column('confidence', sa.Float(), nullable=False),
        sa.Column('decision', sa.String(length=32), nullable=False),
        sa.Column('corrected_class', sa.String(length=64), nullable=True),
        sa.Column('corrected_fdi', sa.Integer(), nullable=True),
        sa.Column('reviewer', sa.String(length=128), nullable=False),
        sa.Column('timestamp', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['study_id'], ['studies.study_id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_feedback_events_finding_id'), 'feedback_events', ['finding_id'], unique=False)
    op.create_index(op.f('ix_feedback_events_study_id'), 'feedback_events', ['study_id'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_feedback_events_study_id'), table_name='feedback_events')
    op.drop_index(op.f('ix_feedback_events_finding_id'), table_name='feedback_events')
    op.drop_table('feedback_events')
