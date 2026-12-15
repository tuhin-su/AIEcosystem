#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlacementTarget {
    PrimaryGpu,
    SecondaryGpu { partition_budget_mib: u64 },
    FastRamSlot,
}
